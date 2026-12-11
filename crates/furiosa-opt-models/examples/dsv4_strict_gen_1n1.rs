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
        C4Experts, C4FullIters, C4HeadDim, C4Hidden, C4IndexDim, C4IndexHeads, C4Inter,
        C4Key4Pairs, C4LocalHeads, C4LocalRows, C4LowRank, C4MaxGroups, C4MaxRows, C4OLora, C4OaIn,
        C4Pages8k7, C4QLora, C4QOut, C4SlotRows, C4Slots, C4SlotsPerRow, C4Streams, C4TopKBlocks,
        StrictAttendLeaf, StrictC4State, StrictDispatchPlan, StrictGrBridge, StrictGrRead,
        StrictGrWrite, StrictIndexerLeaf, StrictKvCodecLeaf, StrictLayerAxis, StrictLive,
        StrictMlaOut, StrictMlaQkv, StrictMoeCombineA2a, StrictRouteWeights, StrictRoutedMoe,
        StrictSharedExpert, Tp4StrictC4Stack, dsv4_tp4_strict_c4_1_1_1, dsv4_tp4_strict_c4_1n1,
    },
};
use furiosa_opt_models::ops::{
    attention::{
        compressed::codec::Key4PairAxis,
        sparse::{
            IndexQueryFp8, IndexSuper256Offsets, IndexTail32Offsets, PageBlockOffsets,
            PagedLatentBlocks,
            batched::{IdxGrp, Kblk, Key4Page, Key4Super256, KvPage32, Rw},
        },
    },
    collective::{O4, Pieces},
    hyper::{Dest, GatedDownLayout, GatedUpLayout, Joined},
    linear::{
        fp8_batched::{LayeredFp8Weight, WideDownWeight, WideFp8Weight},
        grouped_moe::cluster_nvfp4_e8::{
            B1, E8, Fh512, FlatGroupE8, FlatLayersE8, Kh, Out, Own, Q18, Q37,
        },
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

fn scale_counts(src: &[usize; GLOBAL_EXPERTS], target_rows: usize) -> [usize; GLOBAL_EXPERTS] {
    let mut raw = [0.0f64; GLOBAL_EXPERTS];
    let mut fl = [0usize; GLOBAL_EXPERTS];
    let mut sum = 0usize;
    for e in 0..GLOBAL_EXPERTS {
        raw[e] = (src[e] as f64) * (target_rows as f64) / 4080.0;
        fl[e] = (raw[e].floor() as usize).min(target_rows);
        sum += fl[e];
    }
    let want = TOP_K * target_rows;
    if sum < want {
        let mut order: Vec<usize> = (0..GLOBAL_EXPERTS).collect();
        order.sort_by(|&a, &b| (raw[b] - fl[b] as f64).total_cmp(&(raw[a] - fl[a] as f64)));
        let mut rem = want - sum;
        for e in order {
            if rem == 0 {
                break;
            }
            if fl[e] < target_rows {
                fl[e] += 1;
                rem -= 1;
            }
        }
    } else if sum > want {
        let mut order: Vec<usize> = (0..GLOBAL_EXPERTS).collect();
        order.sort_by(|&a, &b| (raw[a] - fl[a] as f64).total_cmp(&(raw[b] - fl[b] as f64)));
        let mut rem = sum - want;
        for e in order {
            if rem == 0 {
                break;
            }
            if fl[e] > 0 {
                fl[e] -= 1;
                rem -= 1;
            }
        }
    }
    fl
}

fn build_base_e8_weights() -> (Vec<i8>, Vec<i8>) {
    let gu_slice_bytes = Q37::SIZE * B1::SIZE;
    let dn_slice_bytes = Q18::SIZE * B1::SIZE;
    let mut dst_gu = vec![0i8; NUM_CHIPS * C4Experts::SIZE * Kh::SIZE * gu_slice_bytes];
    let mut dst_dn =
        vec![0i8; NUM_CHIPS * C4Experts::SIZE * (Fh512::SIZE / 64) * Own::SIZE * dn_slice_bytes];

    const CODE_TBL: [u8; 10] = [1, 2, 3, 4, 5, 9, 10, 11, 12, 13];
    let scale_tbl: [i8; 5] = [
        f8e4m3::to_buf(&[f8e4m3::from_f32(0.5)])[0] as i8,
        f8e4m3::to_buf(&[f8e4m3::from_f32(0.75)])[0] as i8,
        f8e4m3::to_buf(&[f8e4m3::from_f32(1.0)])[0] as i8,
        f8e4m3::to_buf(&[f8e4m3::from_f32(1.25)])[0] as i8,
        f8e4m3::to_buf(&[f8e4m3::from_f32(1.5)])[0] as i8,
    ];

    for c in 0..NUM_CHIPS {
        for e in 0..C4Experts::SIZE {
            let g_ts = ((1.0f32 / 256.0) * (1.0 + (e % 4) as f32 * 0.125)).to_le_bytes();
            let u_ts = ((1.0f32 / 256.0) * (1.0 + ((e + 1) % 4) as f32 * 0.125)).to_le_bytes();
            for kh in 0..Kh::SIZE {
                let off = ((c * C4Experts::SIZE + e) * Kh::SIZE + kh) * gu_slice_bytes;
                let sl = &mut dst_gu[off..off + gu_slice_bytes];
                let p0 = CODE_TBL[(e + kh) % 10];
                let p1 = CODE_TBL[(e + kh + 5) % 10];
                sl[0..32768].fill((p0 | (p1 << 4)) as i8);
                sl[32768..36864].fill(scale_tbl[(e + kh) % 5]);
                for b in 0..4 {
                    sl[36864 + b] = g_ts[b] as i8;
                    sl[36896 + b] = u_ts[b] as i8;
                }
            }
            for fb in 0..(Fh512::SIZE / 64) {
                for own in 0..Own::SIZE {
                    let off = (((c * C4Experts::SIZE + e) * (Fh512::SIZE / 64) + fb) * Own::SIZE
                        + own)
                        * dn_slice_bytes;
                    let sl = &mut dst_dn[off..off + dn_slice_bytes];
                    let p0 = CODE_TBL[(e + own + fb) % 10];
                    let p1 = CODE_TBL[(e + own + fb + 3) % 10];
                    sl[0..16384].fill((p0 | (p1 << 4)) as i8);
                    sl[16384..18432].fill(scale_tbl[(e + own) % 5]);
                }
            }
        }
    }
    (dst_gu, dst_dn)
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

async fn upload_wide_down_fp8<const L: usize, In: AxisName, OutA: AxisName>(
    device: &mut Device,
    seed: usize,
) -> WideDownWeight<StrictLayerAxis<L>, In, OutA, Chips> {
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
            OutA / (OutA / 8),
            In / (In / 32),
            OutA % (OutA / 8),
            In % (In / 32)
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
    symmetric_chips: bool,
    moe_plan: StrictDispatchPlan<4>,
    moe_weights: StrictRouteWeights,
    live_local: StrictLive,
}

async fn build_e8_cell(
    device: &mut Device,
    name: &'static str,
    local_rows: usize,
    raw_layer0: &[usize; GLOBAL_EXPERTS],
    symmetric_chips: bool,
) -> CellPlan {
    const L: usize = 4;
    let global_rows = local_rows * NUM_CHIPS;
    let max_g = C4MaxGroups::SIZE;
    let max_r = C4MaxRows::SIZE;
    let gu_expert_bytes = (Kh::SIZE * Q37::SIZE * B1::SIZE) as i32;
    let dn_expert_bytes = ((Fh512::SIZE / 64) * Own::SIZE * Q18::SIZE * B1::SIZE) as i32;
    let row_x4_bytes = (C4Hidden::SIZE / 2) as i32;
    let slot_bytes = C4Hidden::SIZE as i32;
    let dump_base_slot = NUM_CHIPS * C4LocalRows::SIZE * C4SlotsPerRow::SIZE;
    let dump_slot_span = C4Slots::SIZE - dump_base_slot;
    assert!(dump_slot_span >= 64);

    let scaled = scale_counts(raw_layer0, global_rows);
    let raw_peak = *scaled.iter().max().unwrap();

    let mut exp_rows: Vec<Vec<(usize, usize)>> = vec![Vec::new(); GLOBAL_EXPERTS];
    if symmetric_chips {
        for r_loc in 0..local_rows {
            for s in 0..TOP_K {
                let e = (r_loc * TOP_K + s) % GLOBAL_EXPERTS;
                for c in 0..NUM_CHIPS {
                    let r = c * local_rows + r_loc;
                    exp_rows[e].push((r, s));
                }
            }
        }
    } else {
        let mut cursor = 0usize;
        let mut row_slot = vec![0usize; global_rows];
        for e in 0..GLOBAL_EXPERTS {
            for _ in 0..scaled[e] {
                let r = cursor % global_rows;
                cursor += 1;
                let s = row_slot[r] % C4SlotsPerRow::SIZE;
                row_slot[r] += 1;
                exp_rows[e].push((r, s));
            }
        }
    }

    let mut blks: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
    let mut active_choices = 0usize;
    for e in 0..GLOBAL_EXPERTS {
        let mut pos = 0;
        while pos < exp_rows[e].len() {
            let end = (pos + max_r).min(exp_rows[e].len());
            active_choices += end - pos;
            blks.push((e, exp_rows[e][pos..end].to_vec()));
            pos = end;
        }
    }
    let expected_choices = TOP_K * global_rows;
    let clamped = expected_choices.saturating_sub(active_choices);
    assert_eq!(clamped, 0, "{name}: unexpected clamping");

    blks.sort_by(|a, b| b.1.len().cmp(&a.1.len()));
    while blks.len() % E8::SIZE != 0 {
        blks.push((0, Vec::new()));
    }
    let ng = blks.len() / E8::SIZE;
    assert!(ng <= max_g, "{name}: active_groups {ng} > max_g {max_g}");

    let mut active_groups = vec![0i32; NUM_CHIPS * L * E8::SIZE];
    let mut gu_offsets = vec![0i32; NUM_CHIPS * L * max_g * E8::SIZE];
    let mut dn_offsets = vec![0i32; NUM_CHIPS * L * max_g * E8::SIZE];
    let mut gather_offsets = vec![0i32; NUM_CHIPS * L * max_g * E8::SIZE * max_r];
    let mut scatter_offsets: Vec<i32> = (0..(NUM_CHIPS * L * max_g * (max_r / 64) * E8::SIZE * 64))
        .map(|i| ((dump_base_slot + (i % dump_slot_span)) as i32) * slot_bytes)
        .collect();
    let mut row_lens = vec![0i32; NUM_CHIPS * L * max_g * E8::SIZE];
    let mut group_quarters = vec![1i32; NUM_CHIPS * L * max_g * E8::SIZE];
    let mut group_blocks = vec![1i32; NUM_CHIPS * L * max_g * E8::SIZE];

    let mut grp_maxes = Vec::with_capacity(ng);
    let mut cl_imbalances = Vec::with_capacity(ng);
    for g in 0..ng {
        let mut c0_max = 0usize;
        let mut c1_max = 0usize;
        for slot in 0..E8::SIZE {
            let phys_e8 = if g % 2 == 1 { slot ^ 4 } else { slot };
            let len = blks[g * E8::SIZE + slot].1.len();
            if phys_e8 < 4 {
                c0_max = c0_max.max(len);
            } else {
                c1_max = c1_max.max(len);
            }
        }
        grp_maxes.push(c0_max.max(c1_max));
        cl_imbalances.push(c0_max.abs_diff(c1_max));
    }
    println!(
        "ROUTING_AUDIT cell={name} symmetric={symmetric_chips} local={local_rows} global={global_rows} raw_npz_peak={raw_peak} clamped={clamped} active_choices={active_choices} active_groups={ng} group_maxes={grp_maxes:?} cluster_imbal={cl_imbalances:?}"
    );

    for l in 0..L {
        for c in 0..NUM_CHIPS {
            for e8 in 0..E8::SIZE {
                active_groups[(c * L + l) * E8::SIZE + e8] = ng as i32;
            }
            for g in 0..ng {
                let mut g_max_len = 0usize;
                for slot in 0..E8::SIZE {
                    let phys_e8 = if g % 2 == 1 { slot ^ 4 } else { slot };
                    let (eid, ref entries) = blks[g * E8::SIZE + slot];
                    let len = entries.len().min(max_r);
                    g_max_len = g_max_len.max(len);
                    let ge_idx = ((c * L + l) * max_g + g) * E8::SIZE + phys_e8;
                    gu_offsets[ge_idx] = (eid as i32) * gu_expert_bytes;
                    dn_offsets[ge_idx] = (eid as i32) * dn_expert_bytes;
                    row_lens[ge_idx] = len as i32;
                    for (ri, &(row_id, slot_id)) in entries.iter().take(len).enumerate() {
                        let phys_row =
                            (row_id / local_rows) * C4LocalRows::SIZE + (row_id % local_rows);
                        gather_offsets[ge_idx * max_r + ri] = (phys_row as i32) * row_x4_bytes;
                        let blk64 = ri / 64;
                        let in64 = ri % 64;
                        let sc_idx = ((((c * L + l) * max_g + g) * (max_r / 64) + blk64)
                            * E8::SIZE
                            + phys_e8)
                            * 64
                            + in64;
                        scatter_offsets[sc_idx] =
                            ((phys_row * C4SlotsPerRow::SIZE + slot_id) as i32) * slot_bytes;
                    }
                }
                let q = g_max_len.div_ceil(32).max(1) as i32;
                let b = g_max_len.div_ceil(64).max(1) as i32;
                for e8 in 0..E8::SIZE {
                    let ge_idx = ((c * L + l) * max_g + g) * E8::SIZE + e8;
                    group_quarters[ge_idx] = q;
                    group_blocks[ge_idx] = b;
                }
            }
        }
    }

    const BASE_W: [f32; 6] = [0.24, 0.20, 0.17, 0.15, 0.13, 0.11];
    let mut local_w = vec![0.0f32; NUM_CHIPS * C4SlotRows::SIZE * 16];
    for c in 0..NUM_CHIPS {
        for r_id in 0..global_rows {
            let phys_row = (r_id / local_rows) * C4LocalRows::SIZE + (r_id % local_rows);
            for s in 0..C4SlotsPerRow::SIZE {
                local_w[(c * C4SlotRows::SIZE + phys_row) * 16 + s] = BASE_W[s % TOP_K] * 0.0625;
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

    let moe_plan =
        StrictDispatchPlan::<4> {
            active_groups: HostTensor::<
                i32,
                m![{ Chips }, { Symbol<FlatLayersE8<StrictLayerAxis<4>>> }],
            >::from_vec(active_groups)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
            gu_offsets: HostTensor::<
                i32,
                m![{ Chips }, { Symbol<StrictLayerAxis<4>> }, C4MaxGroups, E8],
            >::from_vec(gu_offsets)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
            dn_offsets: HostTensor::<
                i32,
                m![{ Chips }, { Symbol<StrictLayerAxis<4>> }, C4MaxGroups, E8],
            >::from_vec(dn_offsets)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
            gather_offsets: HostTensor::<
                i32,
                m![
                    { Chips },
                    { Symbol<StrictLayerAxis<4>> },
                    C4MaxGroups,
                    E8,
                    C4MaxRows
                ],
            >::from_vec(gather_offsets)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
            scatter_offsets: HostTensor::<
                i32,
                m![
                    { Chips },
                    { Symbol<StrictLayerAxis<4>> },
                    C4MaxGroups,
                    C4MaxRows / 64,
                    E8,
                    C4MaxRows % 64
                ],
            >::from_vec(scatter_offsets)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
            row_lens: HostTensor::<
                i32,
                m![{ Chips }, { Symbol<StrictLayerAxis<4>> }, C4MaxGroups, E8],
            >::from_vec(row_lens)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
            group_quarters: HostTensor::<
                i32,
                m![
                    { Chips },
                    { Symbol<FlatGroupE8<StrictLayerAxis<4>, C4MaxGroups>> }
                ],
            >::from_vec(group_quarters)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
            group_blocks: HostTensor::<
                i32,
                m![
                    { Chips },
                    { Symbol<FlatGroupE8<StrictLayerAxis<4>, C4MaxGroups>> }
                ],
            >::from_vec(group_blocks)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        };
    let moe_weights = HostTensor::<f32, m![{ Chips }, C4SlotRows, 16]>::from_vec(local_w)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let live_local = HostTensor::<i32, m![{ Chips }, 1 # 8]>::from_vec(make_live(local_rows))
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();

    CellPlan {
        name,
        local_rows,
        global_rows,
        symmetric_chips,
        moe_plan,
        moe_weights,
        live_local,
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
        slots: HostTensor::<f8e4m3, m![{ Chips }, C4Slots, Own, Out]>::from_vec(vec![
            f8e4m3::from_f32(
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
            HostTensor::<i8, m![{ Chips }, C4Key4Pairs, Key4PairAxis, C4IndexDim / 2]>::from_vec(
                vec![0x11i8; NUM_CHIPS * C4Key4Pairs::SIZE * 2 * (C4IndexDim::SIZE / 2)],
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        idx_scores_256: HostTensor::<
            bf16,
            m![
                { Chips },
                C4LocalRows / 128,
                C4FullIters,
                Rw,
                IdxGrp,
                Key4Super256
            ],
        >::from_vec(vec![
            bf16::from_f32(0.0);
            NUM_CHIPS
                * C4LocalRows::SIZE
                * C4FullIters::SIZE
                * IdxGrp::SIZE
                * Key4Super256::SIZE
        ])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        idx_scores_32:
            HostTensor::<bf16, m![{ Chips }, C4LocalRows / 128, Rw, IdxGrp, Key4Page]>::from_vec(
                vec![
                    bf16::from_f32(0.0);
                    NUM_CHIPS * C4LocalRows::SIZE * IdxGrp::SIZE * Key4Page::SIZE
                ],
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
    }
}

fn check_streams(label: &str, data: &[bf16], local_rows: usize, require_chip_eq: bool) {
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
    if require_chip_eq {
        assert_eq!(max_chip_diff, 0.0, "{label}: cross-chip divergence");
    }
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
        let (base_gu, base_dn) = build_base_e8_weights();
        let mut device =
            Device::new(dsv4_tp4_strict_c4_1n1.topology()).expect("open 4-chip RNGD");

        let gu = HostTensor::<
            i8,
            m![{ Chips }, { Symbol<StrictLayerAxis<4>> }, C4Experts, Kh, Q37, B1],
        >::from_vec(tile_per_chip(&base_gu, 4))
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let dn = HostTensor::<
            i8,
            m![{ Chips }, { Symbol<StrictLayerAxis<4>> }, C4Experts, Own, Fh512 / 64, Q18, B1],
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
            gr_attn_bridge: {
                let w = upload_gr_write::<4, true>(&mut device).await;
                let r = upload_gr_read::<4, true>(&mut device).await;
                StrictGrBridge {
                    norm: w.norm,
                    inject: w.inject,
                    read_norm: r.norm,
                }
            },
            moe_shared: StrictSharedExpert {
                gate: upload_wide_fp8::<4, C4Hidden, C4Inter>(&mut device, 6).await,
                up: upload_wide_fp8::<4, C4Hidden, C4Inter>(&mut device, 7).await,
            },
            moe_routed: StrictRoutedMoe { gu, dn },
            moe_combine_a2a: StrictMoeCombineA2a {
                shared_down: upload_wide_down_fp8::<4, C4Inter, C4Hidden>(&mut device, 8).await,
            },
            gr_moe_bridge: {
                let w = upload_gr_write::<4, false>(&mut device).await;
                let r = upload_gr_read::<4, false>(&mut device).await;
                StrictGrBridge {
                    norm: w.norm,
                    inject: w.inject,
                    read_norm: r.norm,
                }
            },
            gr_moe_write: upload_gr_write::<4, false>(&mut device).await,
        };

        let kv_cache: PagedLatentBlocks<C4Pages8k7, C4HeadDim, Chips> =
            HostTensor::<f8e4m3, m![{ Chips }, C4Pages8k7 / 32, KvPage32, C4HeadDim]>::from_vec(vec![
                f8e4m3::from_f32(0.125);
                NUM_CHIPS * C4Pages8k7::SIZE * C4HeadDim::SIZE
            ])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();

        let waves = C4LocalRows::SIZE / Rw::SIZE;
        let kv_pages32 = C4Pages8k7::SIZE / 32;
        let mut blk_off =
            vec![0i32; NUM_CHIPS * waves * C4TopKBlocks::SIZE * Rw::SIZE * (Kblk::SIZE / 32)];
        for c in 0..NUM_CHIPS {
            for w in 0..waves {
                for b4 in 0..C4TopKBlocks::SIZE {
                    for r in 0..Rw::SIZE {
                        for p4 in 0..(Kblk::SIZE / 32) {
                            let blk16 = b4 * 4 + p4;
                            let pg32 = ((w * 128 + r) * 19 + blk16 * 17) % kv_pages32;
                            let idx = ((((c * waves + w) * C4TopKBlocks::SIZE + b4) * Rw::SIZE + r)
                                * (Kblk::SIZE / 32))
                                + p4;
                            blk_off[idx] = (pg32 * 32 * C4HeadDim::SIZE) as i32;
                        }
                    }
                }
            }
        }
        let block_offsets: PageBlockOffsets<C4LocalRows, C4TopKBlocks, Chips> =
            HostTensor::<i32, m![{ Chips }, C4LocalRows / 128, C4TopKBlocks, Rw, Kblk / 32]>::from_vec(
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
                pair_off[c * (C4LocalRows::SIZE / 2) + p] = ((p % C4Key4Pairs::SIZE) * 128) as i32;
            }
        }
        let key4_pair_offsets =
            HostTensor::<i32, m![{ Chips }, C4LocalRows / 2]>::from_vec(pair_off)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();

        let mut off256 = vec![0i32; NUM_CHIPS * waves * C4FullIters::SIZE * Rw::SIZE * IdxGrp::SIZE];
        let mut off32 = vec![0i32; NUM_CHIPS * waves * Rw::SIZE * IdxGrp::SIZE];
        for c in 0..NUM_CHIPS {
            for w in 0..waves {
                for r in 0..Rw::SIZE {
                    for g in 0..IdxGrp::SIZE {
                        for it in 0..C4FullIters::SIZE {
                            let blk = (it * 4 + g + r) % 8;
                            let idx = (((c * waves + w) * C4FullIters::SIZE + it) * Rw::SIZE + r)
                                * IdxGrp::SIZE
                                + g;
                            off256[idx] = (blk * 16384) as i32;
                        }
                        let pg32 = 64 + ((g + r) % 4);
                        let idx32 = ((c * waves + w) * Rw::SIZE + r) * IdxGrp::SIZE + g;
                        off32[idx32] = (pg32 * 2048) as i32;
                    }
                }
            }
        }
        let idx_off_256: IndexSuper256Offsets<C4LocalRows, C4FullIters, Chips> =
            HostTensor::<i32, m![{ Chips }, C4LocalRows / 128, C4FullIters, Rw, IdxGrp]>::from_vec(
                off256,
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let idx_off_32: IndexTail32Offsets<C4LocalRows, Chips> =
            HostTensor::<i32, m![{ Chips }, C4LocalRows / 128, Rw, IdxGrp]>::from_vec(off32)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();

        let init_streams =
            vec![bf16::from_f32(0.25); NUM_CHIPS * C4LocalRows::SIZE * C4Streams::SIZE * C4Hidden::SIZE];
        let mut state = init_state(&mut device, &init_streams).await;
        println!(
            "SETUP uploaded 4L C4 (8.7K KV + exact 2,176 C4 Key4 [2x1024+128] + TP4 E8 REAP64) in {:.2}s",
            t0.elapsed().as_secs_f64()
        );

        let uniform_cell = build_e8_cell(&mut device, "4d_d1792_uniform", 448, &real40l[0], true).await;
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
                &idx_off_256,
                &idx_off_32,
                &uniform_cell.moe_plan,
                &uniform_cell.moe_weights,
                &uniform_cell.live_local,
            ),
        )
        .await
        .expect("launch uniform parity");
        let out_u = state
            .streams
            .to_host::<m![{ Chips }, C4LocalRows, C4Streams, C4Hidden]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        check_streams("1+2+1_4d_uniform_parity", &out_u, uniform_cell.local_rows, true);

        let cells = [
            build_e8_cell(&mut device, "4d_d1792_448c", 448, &real40l[0], false).await,
            build_e8_cell(&mut device, "4p_1024c", 1024, &real40l[0], false).await,
        ];

        for cell in &cells {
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
                        &idx_off_256,
                        &idx_off_32,
                        &cell.moe_plan,
                        &cell.moe_weights,
                        &cell.live_local,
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
            check_streams(
                &format!("1+2+1_{}", cell.name),
                &out_4l,
                cell.local_rows,
                cell.symmetric_chips,
            );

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
                        &idx_off_256,
                        &idx_off_32,
                        &cell.moe_plan,
                        &cell.moe_weights,
                        &cell.live_local,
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
            check_streams(
                &format!("1+1+1_{}", cell.name),
                &out_3l,
                cell.local_rows,
                cell.symmetric_chips,
            );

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
