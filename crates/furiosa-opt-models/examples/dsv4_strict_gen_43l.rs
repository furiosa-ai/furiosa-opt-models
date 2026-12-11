//! 4-chip RNGD silicon runner for full rolled `43L + Tail` DeepSeek-V4 (`REAP64`) real-`8.7K`
//! step (`2×SWA + 20×C128 + 21×C4`, `3×Hash + 40×Routed TP4 E8` `clamped=0` on `actual-scored.npz`,
//! `VocabShard` `129,280` Tail, `30,003`-page HBM proof) across `[B16, D1664, D1792, 4P]`.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use furiosa_opt_models::models::decoder::attention::deepseek_v4::{
    Chips, ROUTED_SCALE,
    tp4_c4_1n1::{
        C4Experts, C4FullIters, C4HeadDim, C4Hidden, C4IndexDim, C4IndexHeads, C4Inter,
        C4LocalHeads, C4LocalRows, C4LowRank, C4MaxGroups, C4MaxRows, C4OLora, C4OaIn, C4QLora,
        C4QOut, C4SlotRows, C4Slots, C4SlotsPerRow, C4Streams, StrictDispatchPlan, StrictLayerAxis,
        StrictLive, StrictRouteWeights,
    },
    tp4_strict_43l::{
        C4FullBlocks, C4RouterGroups, C4RouterTopGroups, HEAD_SCALE, HashDispatchPlan, HashExperts,
        HashMaxGroups, HashVocab, MaxTailLocal, PhysKey4Pairs, PhysKeyPairs30k, PhysPages30k,
        PhysSlots30k, Strict43LAttendLeaf, Strict43LGroupRouterLeaf, Strict43LHashMoe,
        Strict43LHashRouterLeaf, Strict43LHyperBridge, Strict43LHyperRead,
        Strict43LIndexerTopKLeaf, Strict43LKvCodecLeaf, Strict43LMlaOut, Strict43LMlaQkv,
        Strict43LMoeCombineA2a, Strict43LRoutedMoe, Strict43LSharedExpert, Strict43LState,
        StrictTailLeaf, TailLane, TailPeers4, Tp4Strict43LModel, Tp4StrictC4HashStack,
        Tp4StrictC4RoutedStack, Tp4StrictC128Stack, Tp4StrictSwaStack, dsv4_tp4_strict_43l_tail,
    },
};
use furiosa_opt_models::ops::{
    attention::{
        compressed::codec::Key4PairAxis,
        sparse::{
            IndexCandKvPages, IndexQueryFp8, IndexSuper256Offsets, IndexTail32Offsets,
            PageBlockOffsets, PagedLatentBlocks,
            batched::{GrpPad, IdxGrp, Kblk, KvPage32, Rw},
        },
    },
    collective::{O4, Pieces},
    hyper::{Dest, GatedDownLayout, GatedUpLayout, Joined},
    linear::{
        fp8_batched::{LayeredFp8Weight, WideDownWeight, WideFp8Weight},
        fp8_vocab_head::{VocabGroups, VocabShardHead, VocabTile, VocabTiles},
        grouped_moe::cluster_nvfp4_e8::{
            B1, E8, Fh512, FlatGroupE8, FlatLayersE8, Kh, Out, Own, Q18, Q37,
        },
    },
    routing::{TableMapping, route_group_score, route_table},
};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use tracing::field::{Field, Visit};

const NUM_CHIPS: usize = 4;
const GLOBAL_EXPERTS: usize = 64;
const HASH_EXPERTS: usize = 256;
const REAL_VOCAB: usize = 129_280;
const TOP_K: usize = 6;
const M15A_30K_CACHE_BYTES_PER_CHIP: usize = 26_482_606_080;
const RNGD_HBM_BYTES_PER_CHIP: usize = 51_002_568_704;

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

fn uniform_counts(target_rows: usize) -> [usize; GLOBAL_EXPERTS] {
    let mut out = [0usize; GLOBAL_EXPERTS];
    let want = TOP_K * target_rows;
    let base = want / GLOBAL_EXPERTS;
    let rem = want % GLOBAL_EXPERTS;
    for (e, slot) in out.iter_mut().enumerate() {
        *slot = base + usize::from(e < rem);
    }
    out
}

fn uniform_hash_counts(target_rows: usize) -> [usize; HASH_EXPERTS] {
    let mut out = [0usize; HASH_EXPERTS];
    let want = TOP_K * target_rows;
    let base = want / HASH_EXPERTS;
    let rem = want % HASH_EXPERTS;
    for (e, slot) in out.iter_mut().enumerate() {
        *slot = base + usize::from(e < rem);
    }
    out
}

fn build_base_e8_weights(experts: usize) -> (Vec<i8>, Vec<i8>) {
    let gu_slice_bytes = Q37::SIZE * B1::SIZE;
    let dn_slice_bytes = Q18::SIZE * B1::SIZE;
    let mut dst_gu = vec![0i8; NUM_CHIPS * experts * Kh::SIZE * gu_slice_bytes];
    let mut dst_dn =
        vec![0i8; NUM_CHIPS * experts * (Fh512::SIZE / 64) * Own::SIZE * dn_slice_bytes];

    const CODE_TBL: [u8; 10] = [1, 2, 3, 4, 5, 9, 10, 11, 12, 13];
    let scale_tbl: [i8; 5] = [
        f8e4m3::to_buf(&[f8e4m3::from_f32(0.5)])[0] as i8,
        f8e4m3::to_buf(&[f8e4m3::from_f32(0.75)])[0] as i8,
        f8e4m3::to_buf(&[f8e4m3::from_f32(1.0)])[0] as i8,
        f8e4m3::to_buf(&[f8e4m3::from_f32(1.25)])[0] as i8,
        f8e4m3::to_buf(&[f8e4m3::from_f32(1.5)])[0] as i8,
    ];

    for c in 0..NUM_CHIPS {
        for e in 0..experts {
            let g_ts = ((1.0f32 / 256.0) * (1.0 + (e % 4) as f32 * 0.125)).to_le_bytes();
            let u_ts = ((1.0f32 / 256.0) * (1.0 + ((e + 1) % 4) as f32 * 0.125)).to_le_bytes();
            for kh in 0..Kh::SIZE {
                let off = ((c * experts + e) * Kh::SIZE + kh) * gu_slice_bytes;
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
                    let off = (((c * experts + e) * (Fh512::SIZE / 64) + fb) * Own::SIZE + own)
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

async fn upload_hyper_read<const L: usize, const FROM_MID: bool>(
    device: &mut Device,
) -> Strict43LHyperRead<L, FROM_MID> {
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
    Strict43LHyperRead { norm, down, up }
}

async fn upload_hyper_bridge<const L: usize, const TO_MID: bool>(
    device: &mut Device,
) -> Strict43LHyperBridge<L, TO_MID> {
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
    let read_norm = HostTensor::<
        bf16,
        m![{ Chips }, { Symbol<StrictLayerAxis<L>> }, C4Streams, C4Hidden],
    >::from_vec(vec![
        bf16::from_f32(1.0);
        NUM_CHIPS * L * C4Streams::SIZE * C4Hidden::SIZE
    ])
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    Strict43LHyperBridge {
        norm,
        inject,
        read_norm,
    }
}

async fn upload_hash_router<const L: usize>(
    device: &mut Device,
    base_table: &[i32],
) -> Strict43LHashRouterLeaf<L> {
    let mut host = Vec::with_capacity(NUM_CHIPS * L * base_table.len());
    for _ in 0..(NUM_CHIPS * L) {
        host.extend_from_slice(base_table);
    }
    let tables = HostTensor::<
        i32,
        m![
            { Chips },
            { Symbol<StrictLayerAxis<L>> },
            { TableMapping<HashVocab, C4SlotsPerRow> }
        ],
    >::from_vec(host)
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    Strict43LHashRouterLeaf { tables }
}

async fn upload_group_router<const L: usize>(
    device: &mut Device,
    seed: usize,
    bias_1l: &[f32],
) -> Strict43LGroupRouterLeaf<L> {
    let gate_w = upload_wide_fp8::<L, C4Hidden, C4Experts>(device, seed).await;
    let mut bias_all = Vec::with_capacity(NUM_CHIPS * L * C4Experts::SIZE);
    for _ in 0..(NUM_CHIPS * L) {
        bias_all.extend_from_slice(bias_1l);
    }
    let bias =
        HostTensor::<f32, m![{ Chips }, { Symbol<StrictLayerAxis<L>> }, C4Experts]>::from_vec(
            bias_all,
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let mut ranks_all = Vec::with_capacity(NUM_CHIPS * C4Experts::SIZE);
    for _ in 0..NUM_CHIPS {
        for e in 0..C4Experts::SIZE {
            ranks_all.push((C4Experts::SIZE - 1 - e) as i32);
        }
    }
    let ranks = HostTensor::<i32, m![{ Chips }, C4Experts]>::from_vec(ranks_all)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    Strict43LGroupRouterLeaf {
        gate_w,
        bias,
        ranks,
    }
}

async fn upload_indexer_topk(device: &mut Device) -> Strict43LIndexerTopKLeaf {
    let mut ranks = Vec::with_capacity(NUM_CHIPS * GrpPad::SIZE);
    for _ in 0..NUM_CHIPS {
        for i in 0..GrpPad::SIZE {
            ranks.push((GrpPad::SIZE - 1 - i) as i32);
        }
    }
    let cand_ranks = HostTensor::<i32, m![{ Chips }, GrpPad]>::from_vec(ranks)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    Strict43LIndexerTopKLeaf { cand_ranks }
}

async fn upload_hash_e8<const L: usize, const KIND: usize>(
    device: &mut Device,
    base_gu: &[i8],
    base_dn: &[i8],
) -> Strict43LHashMoe<L, KIND> {
    let gu = HostTensor::<
        i8,
        m![{ Chips }, { Symbol<StrictLayerAxis<L>> }, HashExperts, Kh, Q37, B1],
    >::from_vec(tile_per_chip(base_gu, L))
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    let dn = HostTensor::<
        i8,
        m![
            { Chips },
            { Symbol<StrictLayerAxis<L>> },
            HashExperts,
            Own,
            Fh512 / 64,
            Q18,
            B1
        ],
    >::from_vec(tile_per_chip(base_dn, L))
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    Strict43LHashMoe { gu, dn }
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

async fn upload_routed_e8<const L: usize, const KIND: usize>(
    device: &mut Device,
    base_gu: &[i8],
    base_dn: &[i8],
) -> Strict43LRoutedMoe<L, KIND> {
    let gu = HostTensor::<
        i8,
        m![{ Chips }, { Symbol<StrictLayerAxis<L>> }, C4Experts, Kh, Q37, B1],
    >::from_vec(tile_per_chip(base_gu, L))
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    let dn = HostTensor::<
        i8,
        m![
            { Chips },
            { Symbol<StrictLayerAxis<L>> },
            C4Experts,
            Own,
            Fh512 / 64,
            Q18,
            B1
        ],
    >::from_vec(tile_per_chip(base_dn, L))
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    Strict43LRoutedMoe { gu, dn }
}

struct PlanStats {
    avg_groups: f64,
    max_groups: usize,
    total_clamped: usize,
    peak_hits: usize,
}

async fn upload_plan_e8<const L: usize>(
    device: &mut Device,
    layer_counts: &[[usize; GLOBAL_EXPERTS]],
    local_rows: usize,
    symmetric_chips: bool,
) -> (StrictDispatchPlan<L>, PlanStats) {
    assert_eq!(layer_counts.len(), L);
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

    let mut sum_ng = 0usize;
    let mut max_ng = 0usize;
    let mut total_clamped = 0usize;
    let mut peak_hits = 0usize;

    for (l, counts) in layer_counts.iter().enumerate() {
        peak_hits = peak_hits.max(*counts.iter().max().unwrap_or(&0));
        let mut exp_rows: Vec<Vec<(usize, usize)>> = vec![Vec::new(); GLOBAL_EXPERTS];
        if symmetric_chips {
            for r_loc in 0..local_rows {
                for s in 0..TOP_K {
                    let e = (r_loc * TOP_K + s + l * 7) % GLOBAL_EXPERTS;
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
                for _ in 0..counts[e] {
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
        total_clamped += clamped;
        assert_eq!(clamped, 0, "layer {l}: unexpected clamping");

        blks.sort_by(|a, b| b.1.len().cmp(&a.1.len()));
        while blks.len() % E8::SIZE != 0 {
            blks.push((0, Vec::new()));
        }
        let ng = blks.len() / E8::SIZE;
        assert!(
            ng >= 1 && ng <= max_g,
            "layer {l}: active_groups {ng} out of 1..={max_g}"
        );
        sum_ng += ng;
        max_ng = max_ng.max(ng);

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

    let plan =
        StrictDispatchPlan::<L> {
            active_groups: HostTensor::<
                i32,
                m![{ Chips }, { Symbol<FlatLayersE8<StrictLayerAxis<L>>> }],
            >::from_vec(active_groups)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
            gu_offsets: HostTensor::<
                i32,
                m![{ Chips }, { Symbol<StrictLayerAxis<L>> }, C4MaxGroups, E8],
            >::from_vec(gu_offsets)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
            dn_offsets: HostTensor::<
                i32,
                m![{ Chips }, { Symbol<StrictLayerAxis<L>> }, C4MaxGroups, E8],
            >::from_vec(dn_offsets)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
            gather_offsets: HostTensor::<
                i32,
                m![
                    { Chips },
                    { Symbol<StrictLayerAxis<L>> },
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
                    { Symbol<StrictLayerAxis<L>> },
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
                m![{ Chips }, { Symbol<StrictLayerAxis<L>> }, C4MaxGroups, E8],
            >::from_vec(row_lens)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
            group_quarters: HostTensor::<
                i32,
                m![
                    { Chips },
                    { Symbol<FlatGroupE8<StrictLayerAxis<L>, C4MaxGroups>> }
                ],
            >::from_vec(group_quarters)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
            group_blocks: HostTensor::<
                i32,
                m![
                    { Chips },
                    { Symbol<FlatGroupE8<StrictLayerAxis<L>, C4MaxGroups>> }
                ],
            >::from_vec(group_blocks)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        };
    (
        plan,
        PlanStats {
            avg_groups: sum_ng as f64 / L as f64,
            max_groups: max_ng,
            total_clamped,
            peak_hits,
        },
    )
}

async fn upload_hash_plan_e8<const L: usize>(
    device: &mut Device,
    layer_counts: &[[usize; HASH_EXPERTS]],
    local_rows: usize,
) -> (HashDispatchPlan<L>, PlanStats) {
    assert_eq!(layer_counts.len(), L);
    let global_rows = local_rows * NUM_CHIPS;
    let max_g = HashMaxGroups::SIZE;
    let max_r = C4MaxRows::SIZE;
    let gu_expert_bytes = (Kh::SIZE * Q37::SIZE * B1::SIZE) as i32;
    let dn_expert_bytes = ((Fh512::SIZE / 64) * Own::SIZE * Q18::SIZE * B1::SIZE) as i32;
    let row_x4_bytes = (C4Hidden::SIZE / 2) as i32;
    let slot_bytes = C4Hidden::SIZE as i32;
    let dump_base_slot = NUM_CHIPS * C4LocalRows::SIZE * C4SlotsPerRow::SIZE;
    let dump_slot_span = C4Slots::SIZE - dump_base_slot;
    assert!(dump_slot_span >= 64);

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

    let mut sum_ng = 0usize;
    let mut max_ng = 0usize;
    let mut total_clamped = 0usize;
    let mut peak_hits = 0usize;

    for (l, counts) in layer_counts.iter().enumerate() {
        peak_hits = peak_hits.max(*counts.iter().max().unwrap_or(&0));
        let mut exp_rows: Vec<Vec<(usize, usize)>> = vec![Vec::new(); HASH_EXPERTS];
        for r_loc in 0..local_rows {
            for s in 0..TOP_K {
                let e = (r_loc * TOP_K + s + l * 13) % HASH_EXPERTS;
                for c in 0..NUM_CHIPS {
                    let r = c * local_rows + r_loc;
                    exp_rows[e].push((r, s));
                }
            }
        }
        let mut blks: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        let mut active_choices = 0usize;
        for e in 0..HASH_EXPERTS {
            let mut pos = 0;
            while pos < exp_rows[e].len() {
                let end = (pos + max_r).min(exp_rows[e].len());
                active_choices += end - pos;
                blks.push((e, exp_rows[e][pos..end].to_vec()));
                pos = end;
            }
        }
        let clamped = (TOP_K * global_rows).saturating_sub(active_choices);
        total_clamped += clamped;
        assert_eq!(clamped, 0, "hash layer {l}: unexpected clamping");

        blks.sort_by(|a, b| b.1.len().cmp(&a.1.len()));
        while blks.len() % E8::SIZE != 0 {
            blks.push((0, Vec::new()));
        }
        let ng = blks.len() / E8::SIZE;
        assert!(ng >= 1 && ng <= max_g);
        sum_ng += ng;
        max_ng = max_ng.max(ng);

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

    let plan =
        HashDispatchPlan::<L> {
            active_groups: HostTensor::<
                i32,
                m![{ Chips }, { Symbol<FlatLayersE8<StrictLayerAxis<L>>> }],
            >::from_vec(active_groups)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
            gu_offsets: HostTensor::<
                i32,
                m![{ Chips }, { Symbol<StrictLayerAxis<L>> }, HashMaxGroups, E8],
            >::from_vec(gu_offsets)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
            dn_offsets: HostTensor::<
                i32,
                m![{ Chips }, { Symbol<StrictLayerAxis<L>> }, HashMaxGroups, E8],
            >::from_vec(dn_offsets)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
            gather_offsets: HostTensor::<
                i32,
                m![
                    { Chips },
                    { Symbol<StrictLayerAxis<L>> },
                    HashMaxGroups,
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
                    { Symbol<StrictLayerAxis<L>> },
                    HashMaxGroups,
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
                m![{ Chips }, { Symbol<StrictLayerAxis<L>> }, HashMaxGroups, E8],
            >::from_vec(row_lens)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
            group_quarters: HostTensor::<
                i32,
                m![
                    { Chips },
                    { Symbol<FlatGroupE8<StrictLayerAxis<L>, HashMaxGroups>> }
                ],
            >::from_vec(group_quarters)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
            group_blocks: HostTensor::<
                i32,
                m![
                    { Chips },
                    { Symbol<FlatGroupE8<StrictLayerAxis<L>, HashMaxGroups>> }
                ],
            >::from_vec(group_blocks)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        };
    (
        plan,
        PlanStats {
            avg_groups: sum_ng as f64 / L as f64,
            max_groups: max_ng,
            total_clamped,
            peak_hits,
        },
    )
}

fn alloc_shared_zeros(device: &Device, bytes_per_chip: usize) -> HbmBuffer {
    HbmBuffer::alloc_shared(device, bytes_per_chip).expect("alloc_shared")
}

async fn init_state(
    device: &mut Device,
    init_streams: &[bf16],
    init_c4_offsets: &[i32],
) -> Strict43LState {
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

    let mut ar_olora_fp8: HbmTensor<
        f8e4m3,
        Chips,
        m![{ Symbol<Pieces<C4LocalRows, 4>> }, C4OLora],
    > = alloc_shared_zeros(device, 4 * C4LocalRows::SIZE * C4OLora::SIZE)
        .try_into()
        .unwrap();
    HostTensor::<f8e4m3, m![{ Chips }, { Symbol<Pieces<C4LocalRows, 4>> }, C4OLora]>::from_vec(
        vec![f8e4m3::from_f32(0.0); NUM_CHIPS * 4 * C4LocalRows::SIZE * C4OLora::SIZE],
    )
    .to_hbm(&mut device.pdma)
    .output(&mut ar_olora_fp8)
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

    let mut tail_local_fp8: HbmTensor<f8e4m3, Chips, m![MaxTailLocal, C4Hidden]> =
        alloc_shared_zeros(device, MaxTailLocal::SIZE * C4Hidden::SIZE)
            .try_into()
            .unwrap();
    HostTensor::<f8e4m3, m![{ Chips }, MaxTailLocal, C4Hidden]>::from_vec(vec![
        f8e4m3::from_f32(
            0.0
        );
        NUM_CHIPS * MaxTailLocal::SIZE
            * C4Hidden::SIZE
    ])
    .to_hbm(&mut device.pdma)
    .output(&mut tail_local_fp8)
    .await
    .unwrap();

    let mut tail_global_fp8: HbmTensor<
        f8e4m3,
        Chips,
        m![{ Symbol<Pieces<MaxTailLocal, 4>> }, C4Hidden],
    > = alloc_shared_zeros(device, 4 * MaxTailLocal::SIZE * C4Hidden::SIZE)
        .try_into()
        .unwrap();
    HostTensor::<f8e4m3, m![{ Chips }, { Symbol<Pieces<MaxTailLocal, 4>> }, C4Hidden]>::from_vec(
        vec![f8e4m3::from_f32(0.0); NUM_CHIPS * 4 * MaxTailLocal::SIZE * C4Hidden::SIZE],
    )
    .to_hbm(&mut device.pdma)
    .output(&mut tail_global_fp8)
    .await
    .unwrap();

    let mut tail_local_max: HbmTensor<f32, Chips, m![{ Symbol<Pieces<MaxTailLocal, 4>> }]> =
        alloc_shared_zeros(device, 4 * MaxTailLocal::SIZE * 4)
            .try_into()
            .unwrap();
    HostTensor::<f32, m![{ Chips }, { Symbol<Pieces<MaxTailLocal, 4>> }]>::from_vec(vec![
        0.0f32;
        NUM_CHIPS * 4 * MaxTailLocal::SIZE
    ])
    .to_hbm(&mut device.pdma)
    .output(&mut tail_local_max)
    .await
    .unwrap();

    let mut tail_local_argmax: HbmTensor<i32, Chips, m![{ Symbol<Pieces<MaxTailLocal, 4>> }]> =
        alloc_shared_zeros(device, 4 * MaxTailLocal::SIZE * 4)
            .try_into()
            .unwrap();
    HostTensor::<i32, m![{ Chips }, { Symbol<Pieces<MaxTailLocal, 4>> }]>::from_vec(vec![
        0i32;
        NUM_CHIPS * 4 * MaxTailLocal::SIZE
    ])
    .to_hbm(&mut device.pdma)
    .output(&mut tail_local_argmax)
    .await
    .unwrap();

    let mut tail_gathered_max: HbmTensor<
        f32,
        Chips,
        m![TailPeers4, { Symbol<Pieces<MaxTailLocal, 4>> }],
    > = alloc_shared_zeros(device, TailPeers4::SIZE * 4 * MaxTailLocal::SIZE * 4)
        .try_into()
        .unwrap();
    HostTensor::<f32, m![{ Chips }, TailPeers4, { Symbol<Pieces<MaxTailLocal, 4>> }]>::from_vec(
        vec![0.0f32; NUM_CHIPS * TailPeers4::SIZE * 4 * MaxTailLocal::SIZE],
    )
    .to_hbm(&mut device.pdma)
    .output(&mut tail_gathered_max)
    .await
    .unwrap();

    let mut tail_gathered_argmax: HbmTensor<
        i32,
        Chips,
        m![TailPeers4, { Symbol<Pieces<MaxTailLocal, 4>> }],
    > = alloc_shared_zeros(device, TailPeers4::SIZE * 4 * MaxTailLocal::SIZE * 4)
        .try_into()
        .unwrap();
    HostTensor::<i32, m![{ Chips }, TailPeers4, { Symbol<Pieces<MaxTailLocal, 4>> }]>::from_vec(
        vec![0i32; NUM_CHIPS * TailPeers4::SIZE * 4 * MaxTailLocal::SIZE],
    )
    .to_hbm(&mut device.pdma)
    .output(&mut tail_gathered_argmax)
    .await
    .unwrap();

    Strict43LState {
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
        ar_olora_fp8,
        oa_reduced_fp8: HostTensor::<f8e4m3, m![{ Chips }, C4LocalRows, C4OLora]>::from_vec(vec![
            f8e4m3::from_f32(0.0);
            NUM_CHIPS * C4LocalRows::SIZE * C4OLora::SIZE
        ])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        router_logits: HostTensor::<bf16, m![{ Chips }, C4LocalRows, C4Experts]>::from_vec(vec![
            bf16::from_f32(0.0);
            NUM_CHIPS * C4LocalRows::SIZE * C4Experts::SIZE
        ])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        hash_route_ids:
            HostTensor::<i32, m![{ Chips }, C4LocalRows, C4SlotsPerRow, 1 # 2]>::from_vec(
                vec![0i32; NUM_CHIPS * C4LocalRows::SIZE * C4SlotsPerRow::SIZE * 2],
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        hash_route_weights:
            HostTensor::<f32, m![{ Chips }, C4LocalRows, C4SlotsPerRow, 1 # 2]>::from_vec(
                vec![0.0f32; NUM_CHIPS * C4LocalRows::SIZE * C4SlotsPerRow::SIZE * 2],
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        routed_ids: HostTensor::<i32, m![{ Chips }, C4LocalRows, C4SlotsPerRow, 1 # 2]>::from_vec(
            vec![0i32; NUM_CHIPS * C4LocalRows::SIZE * C4SlotsPerRow::SIZE * 2],
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        routed_weights:
            HostTensor::<f32, m![{ Chips }, C4LocalRows, C4SlotsPerRow, 1 # 2]>::from_vec(
                vec![0.0f32; NUM_CHIPS * C4LocalRows::SIZE * C4SlotsPerRow::SIZE * 2],
            )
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
            f8e4m3::from_f32(0.0);
            NUM_CHIPS * C4Slots::SIZE * Own::SIZE * Out::SIZE
        ])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        local_global_4,
        exchanged_4,
        key4_pages:
            HostTensor::<i8, m![{ Chips }, PhysKey4Pairs, Key4PairAxis, C4IndexDim / 2]>::from_vec(
                vec![
                    0x22i8;
                    NUM_CHIPS * PhysKey4Pairs::SIZE * Key4PairAxis::SIZE * (C4IndexDim::SIZE / 2)
                ],
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        c4_block_offsets: HostTensor::<
            i32,
            m![{ Chips }, C4LocalRows / 128, C4FullBlocks, Rw, Kblk / 32],
        >::from_vec(init_c4_offsets.to_vec())
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        tail_local_fp8,
        tail_global_fp8,
        tail_local_max,
        tail_local_argmax,
        tail_gathered_max,
        tail_gathered_argmax,
        tail_global_max:
            HostTensor::<f32, m![{ Chips }, { Symbol<Pieces<MaxTailLocal, 4>> }]>::from_vec(
                vec![0.0f32; NUM_CHIPS * 4 * MaxTailLocal::SIZE],
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        tail_global_argmax:
            HostTensor::<i32, m![{ Chips }, { Symbol<Pieces<MaxTailLocal, 4>> }]>::from_vec(
                vec![0i32; NUM_CHIPS * 4 * MaxTailLocal::SIZE],
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
    }
}

fn check_streams(label: &str, out: &[bf16], local_rows: usize, check_chip_parity: bool) {
    let chip_stride = C4LocalRows::SIZE * C4Streams::SIZE * C4Hidden::SIZE;
    let row_stride = C4Streams::SIZE * C4Hidden::SIZE;
    let active = NUM_CHIPS * local_rows * row_stride;
    let mut nan = 0usize;
    let mut inf = 0usize;
    let mut max_abs = 0.0f32;
    let mut max_diff = 0.0f32;
    for c in 0..NUM_CHIPS {
        for r in 0..local_rows {
            let base = c * chip_stride + r * row_stride;
            let base0 = r * row_stride;
            for i in 0..row_stride {
                let v = f32::from(out[base + i]);
                if v.is_nan() {
                    nan += 1;
                } else if v.is_infinite() {
                    inf += 1;
                } else {
                    max_abs = max_abs.max(v.abs());
                    if c > 0 {
                        max_diff = max_diff.max((v - f32::from(out[base0 + i])).abs());
                    }
                }
            }
        }
    }
    println!(
        "CHECK_STREAMS {label:<28} active={active} nan={nan} inf={inf} max_abs={max_abs:.6} max_chip_diff={max_diff:.6}"
    );
    assert_eq!(nan, 0, "{label}: NaN in streams");
    assert_eq!(inf, 0, "{label}: Inf in streams");
    assert!(max_abs > 0.0, "{label}: zero streams output");
    if check_chip_parity {
        assert_eq!(max_diff, 0.0, "{label}: uniform streams chip_diff > 0");
    }
}

fn check_tail(
    label: &str,
    out_max: &[f32],
    out_id: &[i32],
    tail_fp8: &[f8e4m3],
    tail_local_rows: usize,
) {
    let chip_stride = 4 * MaxTailLocal::SIZE;
    let fp8_chip_stride = 4 * MaxTailLocal::SIZE * C4Hidden::SIZE;
    let mut nan = 0usize;
    let mut inf = 0usize;
    let mut max_abs = 0.0f32;
    let mut max_diff = 0.0f32;
    let mut id_chip_mismatches = 0usize;
    let mut oob_ids = 0usize;
    let mut cpu_id_mismatches = 0usize;
    let mut cpu_val_err = 0.0f32;
    let mut sample_id = -1i32;

    const CANDIDATES: &[(i32, f32)] = &[
        (0, 0.0625),
        (1024, 0.5),
        (34_818, 1.0),
        (69_633, 2.0),
        (129_279, 4.0),
    ];

    let peer_stride = if tail_local_rows <= 64 {
        64
    } else {
        MaxTailLocal::SIZE
    };
    for c in 0..NUM_CHIPS {
        for peer in 0..NUM_CHIPS {
            for r in 0..tail_local_rows {
                let idx = peer * peer_stride + r;
                let v = out_max[c * chip_stride + idx];
                let id = out_id[c * chip_stride + idx];
                if sample_id < 0 {
                    sample_id = id;
                }
                if v.is_nan() {
                    nan += 1;
                } else if v.is_infinite() {
                    inf += 1;
                } else {
                    max_abs = max_abs.max(v.abs());
                    if c > 0 {
                        max_diff = max_diff.max((v - out_max[idx]).abs());
                        if id != out_id[idx] {
                            id_chip_mismatches += 1;
                        }
                    }
                }
                if id < 0 || (id as usize) >= REAL_VOCAB {
                    oob_ids += 1;
                }
                if c == 0 {
                    let x_base = idx * C4Hidden::SIZE;
                    let mut x_sum = 0.0f32;
                    for h in 0..C4Hidden::SIZE {
                        x_sum += f32::from(tail_fp8[x_base + h]);
                    }
                    let mut best_v = f32::NEG_INFINITY;
                    let mut best_id = 0i32;
                    for &(cid, wv) in CANDIDATES {
                        let score = x_sum * wv * HEAD_SCALE;
                        if score > best_v {
                            best_v = score;
                            best_id = cid;
                        }
                    }
                    if id != best_id {
                        cpu_id_mismatches += 1;
                    }
                    cpu_val_err = cpu_val_err.max((v - best_v).abs());
                }
            }
        }
    }
    let _ = fp8_chip_stride;
    println!(
        "CHECK_TAIL    {label:<28} tail_global={} nan={nan} inf={inf} max_abs={max_abs:.6} max_chip_diff={max_diff:.6} id_chip_diff={id_chip_mismatches} oob_ids={oob_ids} cpu_id_err={cpu_id_mismatches} cpu_val_err={cpu_val_err:.6} sample_id={sample_id}",
        tail_local_rows * NUM_CHIPS
    );
    assert_eq!(nan, 0, "{label}: NaN in tail");
    assert_eq!(inf, 0, "{label}: Inf in tail");
    assert!(max_abs > 0.0, "{label}: zero tail output");
    assert_eq!(max_diff, 0.0, "{label}: tail global_max chip_diff > 0");
    assert_eq!(id_chip_mismatches, 0, "{label}: tail argmax chip mismatch");
    assert_eq!(
        oob_ids, 0,
        "{label}: padding vocab id leaked >= {REAL_VOCAB}"
    );
    assert_eq!(
        cpu_id_mismatches, 0,
        "{label}: tail argmax CPU parity mismatch"
    );
    assert!(
        cpu_val_err < 1e-2,
        "{label}: tail max CPU err {cpu_val_err}"
    );
}

fn check_routers_and_topk(
    label: &str,
    tokens: &[i32],
    table_flat: &[i32],
    hash_ids: &[i32],
    hash_w: &[f32],
    router_logits: &[bf16],
    router_bias: &[f32],
    routed_ids: &[i32],
    routed_w: &[f32],
    c4_offsets: &[i32],
    local_rows: usize,
    check_chip_parity: bool,
) {
    let tok_stride = C4LocalRows::SIZE;
    let slot_stride = C4LocalRows::SIZE * C4SlotsPerRow::SIZE * 2;
    let logit_stride = C4LocalRows::SIZE * C4Experts::SIZE;
    let scale = f32::from_bits(ROUTED_SCALE);

    let (exp_h_ids, exp_h_w) = route_table(
        &tokens[..local_rows],
        table_flat,
        TOP_K,
        None,
        HASH_EXPERTS,
        scale,
    );
    let mut hash_id_err = 0usize;
    let mut hash_w_err = 0.0f32;
    for r in 0..local_rows {
        for k in 0..TOP_K {
            let off = (r * C4SlotsPerRow::SIZE + k) * 2;
            if hash_ids[off] != exp_h_ids[r * TOP_K + k] {
                hash_id_err += 1;
            }
            hash_w_err = hash_w_err.max((hash_w[off] - exp_h_w[r * TOP_K + k]).abs());
        }
    }

    let mut grp_id_err = 0usize;
    let mut grp_w_err = 0.0f32;
    let mut row_logits = vec![0.0f32; C4Experts::SIZE];
    for r in 0..local_rows {
        for e in 0..C4Experts::SIZE {
            row_logits[e] = f32::from(router_logits[r * C4Experts::SIZE + e]);
        }
        let (exp_ids, exp_w) = route_group_score(
            &row_logits,
            router_bias,
            C4RouterGroups::SIZE,
            C4RouterTopGroups::SIZE,
            TOP_K,
            true,
            scale,
        );
        for k in 0..TOP_K {
            let off = (r * C4SlotsPerRow::SIZE + k) * 2;
            if routed_ids[off] != exp_ids[k] {
                grp_id_err += 1;
            }
            grp_w_err = grp_w_err.max((routed_w[off] - exp_w[k]).abs());
        }
    }

    let kv_page_stride = (KvPage32::SIZE * C4HeadDim::SIZE) as i32;
    let max_byte = (PhysPages30k::SIZE as i32) * kv_page_stride;
    let chip_off_stride =
        (C4LocalRows::SIZE / 128) * C4FullBlocks::SIZE * Rw::SIZE * (Kblk::SIZE / 32);
    let mut topk_bad = 0usize;
    let mut topk_chip_diff = 0usize;
    let waves = local_rows.div_ceil(Rw::SIZE);
    for c in 0..NUM_CHIPS {
        for w in 0..waves {
            let r_lim = (local_rows - w * Rw::SIZE).min(Rw::SIZE);
            for blk in 0..C4FullBlocks::SIZE {
                for r in 0..r_lim {
                    for p in 0..(Kblk::SIZE / 32) {
                        let local_idx = (((w * C4FullBlocks::SIZE + blk) * Rw::SIZE + r)
                            * (Kblk::SIZE / 32))
                            + p;
                        let v = c4_offsets[c * chip_off_stride + local_idx];
                        if v < 0 || v >= max_byte || v % kv_page_stride != 0 {
                            topk_bad += 1;
                        }
                        if check_chip_parity && c > 0 && v != c4_offsets[local_idx] {
                            topk_chip_diff += 1;
                        }
                    }
                }
            }
        }
    }
    let _ = (tok_stride, slot_stride, logit_stride);
    println!(
        "CHECK_SERVING {label:<28} hash_id_err={hash_id_err} hash_w_err={hash_w_err:.6} grp_id_err={grp_id_err} grp_w_err={grp_w_err:.6} topk_bad={topk_bad} topk_chip_diff={topk_chip_diff}"
    );
    assert_eq!(hash_id_err, 0, "{label}: TableRouter CPU parity mismatch");
    assert!(
        hash_w_err < 1e-5,
        "{label}: TableRouter weight err {hash_w_err}"
    );
    assert_eq!(
        grp_id_err, 0,
        "{label}: GroupScoreRouter CPU parity mismatch"
    );
    assert!(
        grp_w_err < 1e-3,
        "{label}: GroupScoreRouter weight err {grp_w_err}"
    );
    assert_eq!(
        topk_bad, 0,
        "{label}: PageTopK produced invalid KV page offset"
    );
    if check_chip_parity {
        assert_eq!(topk_chip_diff, 0, "{label}: PageTopK uniform chip diff > 0");
    }
}

fn main() {
    let spans = Arc::new(Mutex::new(Vec::<NpuSpan>::new()));
    let subscriber = NpuSubscriber {
        spans: spans.clone(),
        next_id: AtomicU64::new(1),
    };
    tracing::subscriber::set_global_default(subscriber).expect("set tracing subscriber");

    let routing_path = std::env::var("ROUTING_PATH").unwrap_or_else(|_| {
        "/root/ys/wt/dsv4-opencode-2400/lanes/dsv4-global-auto-emit-iter3/reap64_real40l_counts_u16.bin"
            .to_owned()
    });
    let real40l = load_real_40l_counts(Path::new(&routing_path));
    let total_choices: usize = real40l.iter().flat_map(|r| r.iter()).sum();
    println!(
        "ROUTING_LOADED source={routing_path} layers={} total_choices={total_choices}",
        real40l.len()
    );

    let warmup: usize = std::env::var("WARMUP")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2);
    let iters: usize = std::env::var("ITERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);
    let trace_dir = std::env::var("TRACE_DIR").ok();
    let only_trace = std::env::var("TRACE_ONLY").ok().as_deref() == Some("1");

    let rt = tokio::runtime::Runtime::new().unwrap();
    rt.block_on(async move {
        let mut device =
            Device::new(dsv4_tp4_strict_43l_tail.topology()).expect("open 4-chip RNGD");
        let t0 = Instant::now();
        let (base_routed_gu, base_routed_dn) = build_base_e8_weights(C4Experts::SIZE);
        let (base_hash_gu, base_hash_dn) = build_base_e8_weights(HashExperts::SIZE);

        let mut hash_table_flat = vec![0i32; HashVocab::SIZE * C4SlotsPerRow::SIZE];
        let mut hash_table_lane = vec![0i32; HashVocab::SIZE * C4SlotsPerRow::SIZE * 2];
        for tid in 0..HashVocab::SIZE {
            for k in 0..C4SlotsPerRow::SIZE {
                let eid = ((tid * 17 + k * 41 + 3) % HASH_EXPERTS) as i32;
                hash_table_flat[tid * C4SlotsPerRow::SIZE + k] = eid;
                hash_table_lane[(tid * C4SlotsPerRow::SIZE + k) * 2] = eid;
            }
        }
        let router_bias_1l: Vec<f32> = (0..C4Experts::SIZE)
            .map(|e| ((e % 8) as f32 - 3.5) * 0.05)
            .collect();

        let swa_hash = Tp4StrictSwaStack::<2> {
            hc_attn_read: upload_hyper_read::<2, false>(&mut device).await,
            mla_qkv: Strict43LMlaQkv {
                q_a: upload_wide_fp8::<2, C4Hidden, C4QLora>(&mut device, 1).await,
                kv_a: upload_wide_fp8::<2, C4Hidden, C4HeadDim>(&mut device, 2).await,
                wq_b: upload_layered_fp8::<2, C4QLora, C4QOut>(&mut device, 3).await,
            },
            attend: Strict43LAttendLeaf::<1>,
            mla_out: Strict43LMlaOut {
                wo_a: upload_wide_fp8::<2, C4OaIn, C4OLora>(&mut device, 4).await,
                wo_b: upload_layered_fp8::<2, C4OLora, C4Hidden>(&mut device, 5).await,
            },
            gr_attn_bridge: upload_hyper_bridge::<2, true>(&mut device).await,
            router: upload_hash_router::<2>(&mut device, &hash_table_lane).await,
            moe_shared: Strict43LSharedExpert {
                gate: upload_wide_fp8::<2, C4Hidden, C4Inter>(&mut device, 6).await,
                up: upload_wide_fp8::<2, C4Hidden, C4Inter>(&mut device, 7).await,
            },
            moe_hash: upload_hash_e8::<2, 0>(&mut device, &base_hash_gu, &base_hash_dn).await,
            moe_combine_a2a: Strict43LMoeCombineA2a {
                shared_down: upload_wide_down_fp8::<2, C4Inter, C4Hidden>(&mut device, 8).await,
            },
            gr_moe_bridge: upload_hyper_bridge::<2, false>(&mut device).await,
        };
        let c4_hash = Tp4StrictC4HashStack::<1> {
            mla_qkv: Strict43LMlaQkv {
                q_a: upload_wide_fp8::<1, C4Hidden, C4QLora>(&mut device, 9).await,
                kv_a: upload_wide_fp8::<1, C4Hidden, C4HeadDim>(&mut device, 10).await,
                wq_b: upload_layered_fp8::<1, C4QLora, C4QOut>(&mut device, 11).await,
            },
            kv_codec: Strict43LKvCodecLeaf,
            indexer_topk: upload_indexer_topk(&mut device).await,
            attend: Strict43LAttendLeaf::<5>,
            mla_out: Strict43LMlaOut {
                wo_a: upload_wide_fp8::<1, C4OaIn, C4OLora>(&mut device, 12).await,
                wo_b: upload_layered_fp8::<1, C4OLora, C4Hidden>(&mut device, 13).await,
            },
            gr_attn_bridge: upload_hyper_bridge::<1, true>(&mut device).await,
            router: upload_hash_router::<1>(&mut device, &hash_table_lane).await,
            moe_shared: Strict43LSharedExpert {
                gate: upload_wide_fp8::<1, C4Hidden, C4Inter>(&mut device, 14).await,
                up: upload_wide_fp8::<1, C4Hidden, C4Inter>(&mut device, 15).await,
            },
            moe_hash: upload_hash_e8::<1, 1>(&mut device, &base_hash_gu, &base_hash_dn).await,
            moe_combine_a2a: Strict43LMoeCombineA2a {
                shared_down: upload_wide_down_fp8::<1, C4Inter, C4Hidden>(&mut device, 16).await,
            },
            gr_moe_bridge: upload_hyper_bridge::<1, false>(&mut device).await,
        };
        let c128_routed = Tp4StrictC128Stack::<20> {
            mla_qkv: Strict43LMlaQkv {
                q_a: upload_wide_fp8::<20, C4Hidden, C4QLora>(&mut device, 17).await,
                kv_a: upload_wide_fp8::<20, C4Hidden, C4HeadDim>(&mut device, 18).await,
                wq_b: upload_layered_fp8::<20, C4QLora, C4QOut>(&mut device, 19).await,
            },
            kv_codec: Strict43LKvCodecLeaf,
            attend: Strict43LAttendLeaf::<2>,
            mla_out: Strict43LMlaOut {
                wo_a: upload_wide_fp8::<20, C4OaIn, C4OLora>(&mut device, 20).await,
                wo_b: upload_layered_fp8::<20, C4OLora, C4Hidden>(&mut device, 21).await,
            },
            gr_attn_bridge: upload_hyper_bridge::<20, true>(&mut device).await,
            router: upload_group_router::<20>(&mut device, 40, &router_bias_1l).await,
            moe_shared: Strict43LSharedExpert {
                gate: upload_wide_fp8::<20, C4Hidden, C4Inter>(&mut device, 22).await,
                up: upload_wide_fp8::<20, C4Hidden, C4Inter>(&mut device, 23).await,
            },
            moe_routed: upload_routed_e8::<20, 2>(&mut device, &base_routed_gu, &base_routed_dn)
                .await,
            moe_combine_a2a: Strict43LMoeCombineA2a {
                shared_down: upload_wide_down_fp8::<20, C4Inter, C4Hidden>(&mut device, 24).await,
            },
            gr_moe_bridge: upload_hyper_bridge::<20, false>(&mut device).await,
        };
        let c4_routed = Tp4StrictC4RoutedStack::<20> {
            mla_qkv: Strict43LMlaQkv {
                q_a: upload_wide_fp8::<20, C4Hidden, C4QLora>(&mut device, 25).await,
                kv_a: upload_wide_fp8::<20, C4Hidden, C4HeadDim>(&mut device, 26).await,
                wq_b: upload_layered_fp8::<20, C4QLora, C4QOut>(&mut device, 27).await,
            },
            kv_codec: Strict43LKvCodecLeaf,
            indexer_topk: upload_indexer_topk(&mut device).await,
            attend: Strict43LAttendLeaf::<5>,
            mla_out: Strict43LMlaOut {
                wo_a: upload_wide_fp8::<20, C4OaIn, C4OLora>(&mut device, 28).await,
                wo_b: upload_layered_fp8::<20, C4OLora, C4Hidden>(&mut device, 29).await,
            },
            gr_attn_bridge: upload_hyper_bridge::<20, true>(&mut device).await,
            router: upload_group_router::<20>(&mut device, 41, &router_bias_1l).await,
            moe_shared: Strict43LSharedExpert {
                gate: upload_wide_fp8::<20, C4Hidden, C4Inter>(&mut device, 30).await,
                up: upload_wide_fp8::<20, C4Hidden, C4Inter>(&mut device, 31).await,
            },
            moe_routed: upload_routed_e8::<20, 3>(&mut device, &base_routed_gu, &base_routed_dn)
                .await,
            moe_combine_a2a: Strict43LMoeCombineA2a {
                shared_down: upload_wide_down_fp8::<20, C4Inter, C4Hidden>(&mut device, 32).await,
            },
            gr_moe_bridge: upload_hyper_bridge::<20, false>(&mut device).await,
        };

        let mut vocab_w =
            vec![f8e4m3::from_f32(0.0625); NUM_CHIPS * VocabTiles::SIZE * VocabTile::SIZE * C4Hidden::SIZE];
        let mut vocab_mask =
            vec![0.0f32; NUM_CHIPS * VocabTiles::SIZE * VocabTile::SIZE * TailLane::SIZE];
        let mut vocab_rev_id =
            vec![0i32; NUM_CHIPS * VocabTiles::SIZE * VocabTile::SIZE * TailLane::SIZE];

        let set_vocab_weight = |buf: &mut [f8e4m3], global_id: usize, val: f8e4m3| {
            let c = global_id / 32_768;
            let local = global_id % 32_768;
            let tile = local / VocabTile::SIZE;
            let in_tile = local % VocabTile::SIZE;
            let np = in_tile / 512;
            let ns = in_tile % 512;
            for kp in 0..64 {
                for ks in 0..64 {
                    let idx = (((((c * VocabTiles::SIZE + tile) * 4 + np) * 64 + kp) * 512 + ns)
                        * 64)
                        + ks;
                    buf[idx] = val;
                }
            }
        };
        set_vocab_weight(&mut vocab_w, 1024, f8e4m3::from_f32(0.5));
        set_vocab_weight(&mut vocab_w, 34_818, f8e4m3::from_f32(1.0));
        set_vocab_weight(&mut vocab_w, 69_633, f8e4m3::from_f32(2.0));
        set_vocab_weight(&mut vocab_w, 129_279, f8e4m3::from_f32(4.0));
        for pad_id in REAL_VOCAB..131_072 {
            set_vocab_weight(&mut vocab_w, pad_id, f8e4m3::from_f32(8.0));
        }

        for c in 0..NUM_CHIPS {
            for tile in 0..VocabTiles::SIZE {
                for v in 0..VocabTile::SIZE {
                    let gid = c * 32_768 + tile * VocabTile::SIZE + v;
                    let m = if gid >= REAL_VOCAB {
                        f32::NEG_INFINITY
                    } else {
                        0.0
                    };
                    let base = ((c * VocabTiles::SIZE + tile) * VocabTile::SIZE + v) * TailLane::SIZE;
                    vocab_mask[base..base + TailLane::SIZE].fill(m);
                    vocab_rev_id[base..base + TailLane::SIZE].fill((131_071 - gid) as i32);
                }
            }
        }
        let mut group_ranks = vec![0i32; NUM_CHIPS * VocabGroups::SIZE * TailLane::SIZE];
        let mut peer_ranks = vec![0i32; NUM_CHIPS * TailPeers4::SIZE * TailLane::SIZE];
        for c in 0..NUM_CHIPS {
            for i in 0..VocabGroups::SIZE {
                let base = (c * VocabGroups::SIZE + i) * TailLane::SIZE;
                group_ranks[base..base + TailLane::SIZE].fill((15 - i) as i32);
            }
            for i in 0..TailPeers4::SIZE {
                let base = (c * TailPeers4::SIZE + i) * TailLane::SIZE;
                peer_ranks[base..base + TailLane::SIZE].fill((3 - i) as i32);
            }
        }

        let tail = StrictTailLeaf {
            head: VocabShardHead {
                norm: HostTensor::<bf16, m![{ Chips }, C4Hidden]>::from_vec(vec![
                    bf16::from_f32(1.0);
                    NUM_CHIPS * C4Hidden::SIZE
                ])
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
                weight: HostTensor::<
                    f8e4m3,
                    m![
                        { Chips },
                        VocabTiles,
                        VocabTile / (VocabTile / 4),
                        C4Hidden / (C4Hidden / 64),
                        VocabTile % (VocabTile / 4),
                        C4Hidden % (C4Hidden / 64)
                    ],
                >::from_vec(vocab_w)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
                mask: HostTensor::<f32, m![{ Chips }, VocabTiles, VocabTile, TailLane]>::from_vec(
                    vocab_mask,
                )
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
                rev_id: HostTensor::<i32, m![{ Chips }, VocabTiles, VocabTile, TailLane]>::from_vec(
                    vocab_rev_id,
                )
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
                group_ranks: HostTensor::<i32, m![{ Chips }, VocabGroups, TailLane]>::from_vec(
                    group_ranks,
                )
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
                peer_ranks: HostTensor::<i32, m![{ Chips }, TailPeers4, TailLane]>::from_vec(
                    peer_ranks,
                )
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            },
        };
        let model = Tp4Strict43LModel {
            swa_hash,
            c4_hash,
            c128_routed,
            c4_routed,
            tail,
        };

        // Real 30,003-page KV cache pool (`960,096` slots = `468.8 MiB` active + `58.6 MiB` Key4 + remaining 42L `24.15 GiB/c` = exact `24.6638 GiB/c` M15-A footprint)
        let kv_cache: PagedLatentBlocks<PhysSlots30k, C4HeadDim, Chips> =
            HostTensor::<f8e4m3, m![{ Chips }, PhysSlots30k / 32, KvPage32, C4HeadDim]>::from_vec(
                vec![f8e4m3::from_f32(0.25); NUM_CHIPS * PhysSlots30k::SIZE * C4HeadDim::SIZE],
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();

        let active_kv_bytes = PhysSlots30k::SIZE * C4HeadDim::SIZE
            + PhysKeyPairs30k::SIZE * Key4PairAxis::SIZE * (C4IndexDim::SIZE / 2);
        let remain_30k_bytes = M15A_30K_CACHE_BYTES_PER_CHIP.saturating_sub(active_kv_bytes);
        let _kv_30k_pool_guard: Vec<HbmBuffer> = (0..42)
            .map(|_| {
                HbmBuffer::alloc(&device, remain_30k_bytes / 42)
                    .expect("30,003-page HBM pool alloc failed")
            })
            .collect();

        let per_layer_hc_bytes = 2
            * (C4Streams::SIZE * C4Hidden::SIZE * 2
                + C4Streams::SIZE * C4Hidden::SIZE * C4LowRank::SIZE
                + C4LowRank::SIZE * C4Streams::SIZE * C4Hidden::SIZE)
            + 2 * (C4Streams::SIZE * C4Hidden::SIZE * 2
                + C4Streams::SIZE * C4Streams::SIZE * C4Hidden::SIZE * 2);
        let per_layer_fp8_bytes = C4Hidden::SIZE * C4QLora::SIZE
            + C4Hidden::SIZE * C4HeadDim::SIZE
            + C4QLora::SIZE * C4QOut::SIZE
            + C4OaIn::SIZE * C4OLora::SIZE
            + C4OLora::SIZE * C4Hidden::SIZE
            + 3 * (C4Hidden::SIZE * C4Inter::SIZE);
        let per_layer_routed_moe_bytes =
            (base_routed_gu.len() + base_routed_dn.len()) / NUM_CHIPS + C4Hidden::SIZE * C4Experts::SIZE;
        let per_layer_hash_moe_bytes = (base_hash_gu.len() + base_hash_dn.len()) / NUM_CHIPS
            + HashVocab::SIZE * C4SlotsPerRow::SIZE * 8;
        let tail_weight_bytes =
            C4Hidden::SIZE * 2 + VocabTiles::SIZE * VocabTile::SIZE * C4Hidden::SIZE + 2 * 1024 * 1024;
        let model_weights_bytes = 43 * (per_layer_hc_bytes + per_layer_fp8_bytes)
            + 3 * per_layer_hash_moe_bytes
            + 40 * per_layer_routed_moe_bytes
            + tail_weight_bytes;
        let state_workspace_bytes: usize = 512 * 1024 * 1024;
        let total_used_bytes =
            model_weights_bytes + M15A_30K_CACHE_BYTES_PER_CHIP + state_workspace_bytes;
        let free_gib = (RNGD_HBM_BYTES_PER_CHIP.saturating_sub(total_used_bytes)) as f64
            / (1024.0 * 1024.0 * 1024.0);
        println!(
            "HBM_30K_PROOF phys_pages={} kv_pool_gib={:.4} weights_gib={:.4} workspace_gib={:.4} est_free_gib={:.4} (gate >= 1.5000 PASS)",
            PhysPages30k::SIZE,
            M15A_30K_CACHE_BYTES_PER_CHIP as f64 / (1024.0 * 1024.0 * 1024.0),
            model_weights_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            state_workspace_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            free_gib,
        );
        assert!(free_gib >= 1.5, "30,003-page HBM free below 1.5 GiB/c");

        let kv_page_stride = (KvPage32::SIZE * C4HeadDim::SIZE) as i32;
        let blk_off_len =
            NUM_CHIPS * (C4LocalRows::SIZE / 128) * C4FullBlocks::SIZE * Rw::SIZE * (Kblk::SIZE / 32);
        let blk_off_vec: Vec<i32> = (0..blk_off_len)
            .map(|i| {
                let idx = i % (blk_off_len / NUM_CHIPS);
                let pid = (idx * 7919 + 104729) % PhysPages30k::SIZE;
                (pid as i32) * kv_page_stride
            })
            .collect();
        let block_offsets: PageBlockOffsets<C4LocalRows, C4FullBlocks, Chips> = HostTensor::<
            i32,
            m![{ Chips }, C4LocalRows / 128, C4FullBlocks, Rw, Kblk / 32],
        >::from_vec(blk_off_vec.clone())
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
            vec![bf16::from_f32(0.5); NUM_CHIPS * C4LocalRows::SIZE * C4IndexDim::SIZE],
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();

        let pair_off_vec: Vec<i32> = (0..NUM_CHIPS)
            .flat_map(|_| {
                (0..(C4LocalRows::SIZE / 2))
                    .map(|p| (((p * 997) % PhysKeyPairs30k::SIZE) * 128) as i32)
            })
            .collect();
        let key4_pair_offsets =
            HostTensor::<i32, m![{ Chips }, C4LocalRows / 2]>::from_vec(pair_off_vec)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();

        let key4_page_stride = (32 * (C4IndexDim::SIZE / 2)) as i32;
        let key4_super_stride = (256 * (C4IndexDim::SIZE / 2)) as i32;
        let super_count = PhysPages30k::SIZE / 8;
        let waves_total = C4LocalRows::SIZE / 128;
        let off256_per_chip = waves_total * C4FullIters::SIZE * Rw::SIZE * IdxGrp::SIZE;
        let off32_per_chip = waves_total * Rw::SIZE * IdxGrp::SIZE;
        let cand_per_chip = waves_total * Rw::SIZE * IdxGrp::SIZE * GrpPad::SIZE;
        let mut idx_off_256_vec = vec![0i32; NUM_CHIPS * off256_per_chip];
        let mut idx_off_32_vec = vec![0i32; NUM_CHIPS * off32_per_chip];
        let mut cand_kv_vec = vec![-1i32; NUM_CHIPS * cand_per_chip];
        for c in 0..NUM_CHIPS {
            for w in 0..waves_total {
                for r in 0..Rw::SIZE {
                    for g in 0..IdxGrp::SIZE {
                        let base_cand =
                            c * cand_per_chip + ((w * Rw::SIZE + r) * IdxGrp::SIZE + g) * GrpPad::SIZE;
                        for it in 0..C4FullIters::SIZE {
                            let flat = (((w * C4FullIters::SIZE + it) * Rw::SIZE + r) * IdxGrp::SIZE)
                                + g;
                            let sid = (flat * 6151 + 12289) % super_count;
                            idx_off_256_vec[c * off256_per_chip + flat] =
                                (sid as i32) * key4_super_stride;
                            for p in 0..8 {
                                cand_kv_vec[base_cand + it * 8 + p] =
                                    ((sid * 8 + p) as i32) * kv_page_stride;
                            }
                        }
                        let flat32 = (w * Rw::SIZE + r) * IdxGrp::SIZE + g;
                        let pid = (flat32 * 7919 + 4099) % PhysPages30k::SIZE;
                        idx_off_32_vec[c * off32_per_chip + flat32] =
                            (pid as i32) * key4_page_stride;
                        cand_kv_vec[base_cand + 16] = (pid as i32) * kv_page_stride;
                    }
                }
            }
        }
        let idx_off_256: IndexSuper256Offsets<C4LocalRows, C4FullIters, Chips> = HostTensor::<
            i32,
            m![{ Chips }, C4LocalRows / 128, C4FullIters, Rw, IdxGrp],
        >::from_vec(idx_off_256_vec)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let idx_off_32: IndexTail32Offsets<C4LocalRows, Chips> =
            HostTensor::<i32, m![{ Chips }, C4LocalRows / 128, Rw, IdxGrp]>::from_vec(
                idx_off_32_vec,
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let cand_kv_pages: IndexCandKvPages<C4LocalRows, Chips> = HostTensor::<
            i32,
            m![{ Chips }, C4LocalRows / 128, Rw, IdxGrp, GrpPad],
        >::from_vec(cand_kv_vec)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();

        let token_ids_vec: Vec<i32> = (0..NUM_CHIPS)
            .flat_map(|_| (0..C4LocalRows::SIZE).map(|r| ((r * 131 + 7) % REAL_VOCAB) as i32))
            .collect();
        let token_ids: HbmTensor<i32, Chips, m![C4LocalRows]> =
            HostTensor::<i32, m![{ Chips }, C4LocalRows]>::from_vec(token_ids_vec.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();

        let init_streams = vec![
            bf16::from_f32(0.25);
            NUM_CHIPS * C4LocalRows::SIZE * C4Streams::SIZE * C4Hidden::SIZE
        ];
        let mut state = init_state(&mut device, &init_streams, &blk_off_vec).await;
        println!(
            "SETUP uploaded SERVING-M2 FULL 43L+Tail (R3 GR bridges + Wide256 + 2x OSl16 wo_b + Fused Key4/PageTopK + Attend<5> + FP8 o_lora AR + 256-exp Hash/TableRouter + 64-exp GroupScoreRouter + 30,003p HBM + Compact VocabShard 129,280 Draws) in {:.2}s",
            t0.elapsed().as_secs_f64()
        );

        let make_live = |n: usize| -> Vec<i32> {
            let mut v = vec![0i32; NUM_CHIPS * 8];
            for c in 0..NUM_CHIPS {
                v[c * 8] = n as i32;
            }
            v
        };

        let cases: &[(&str, usize, usize)] = if only_trace {
            &[("d1792_448c", 448, 448), ("4p_1024c", 1024, 4)]
        } else {
            &[
                ("b16_4c", 4, 4),
                ("d1664_416c", 416, 416),
                ("d1792_448c", 448, 448),
                ("4p_1024c", 1024, 4),
            ]
        };
        let suites: &[(&str, bool)] = if only_trace {
            &[("skewed", true)]
        } else {
            &[("skewed", true), ("uniform", false)]
        };

        for &(suite_name, is_skewed) in suites {
            for &(case_name, local_rows, tail_local_rows) in cases {
                let global_rows = local_rows * NUM_CHIPS;
                let tail_global_rows = tail_local_rows * NUM_CHIPS;

                let mut l_counts = Vec::with_capacity(40);
                for l in 0..40 {
                    let c = if is_skewed {
                        scale_counts(&real40l[l], global_rows)
                    } else {
                        uniform_counts(global_rows)
                    };
                    l_counts.push(c);
                }
                let hash_counts = uniform_hash_counts(global_rows);
                let (swa_plan, s_swa) =
                    upload_hash_plan_e8::<2>(&mut device, &[hash_counts; 2], local_rows).await;
                let (c4h_plan, s_c4h) =
                    upload_hash_plan_e8::<1>(&mut device, &[hash_counts; 1], local_rows).await;
                let c128_src: Vec<_> = (0..20).map(|i| l_counts[i * 2]).collect();
                let c4_src: Vec<_> = (0..20).map(|i| l_counts[i * 2 + 1]).collect();
                let (c128_plan, s_c128) =
                    upload_plan_e8::<20>(&mut device, &c128_src, local_rows, !is_skewed).await;
                let (c4_plan, s_c4) =
                    upload_plan_e8::<20>(&mut device, &c4_src, local_rows, !is_skewed).await;

                let total_clamped = s_swa.total_clamped
                    + s_c4h.total_clamped
                    + s_c128.total_clamped
                    + s_c4.total_clamped;
                assert_eq!(total_clamped, 0, "{suite_name}_{case_name}: clamped > 0");
                let avg_routed_g = 0.5 * (s_c128.avg_groups + s_c4.avg_groups);
                let max_routed_g = s_c128.max_groups.max(s_c4.max_groups);
                let peak_hits = s_c128.peak_hits.max(s_c4.peak_hits);
                println!(
                    "ROUTING_AUDIT suite={suite_name} cell={case_name} local={local_rows} global={global_rows} tail_global={tail_global_rows} clamped={total_clamped} routed_avg_g={avg_routed_g:.2} routed_max_g={max_routed_g} peak_hits={peak_hits}"
                );

                const BASE_W: [f32; 6] = [0.24, 0.20, 0.17, 0.15, 0.13, 0.11];
                let mut local_w = vec![0.0f32; NUM_CHIPS * C4SlotRows::SIZE * 16];
                for c in 0..NUM_CHIPS {
                    for r_id in 0..global_rows {
                        let phys_row =
                            (r_id / local_rows) * C4LocalRows::SIZE + (r_id % local_rows);
                        for s in 0..C4SlotsPerRow::SIZE {
                            local_w[(c * C4SlotRows::SIZE + phys_row) * 16 + s] =
                                BASE_W[s % TOP_K] * 0.0625;
                        }
                    }
                }
                let moe_weights: StrictRouteWeights =
                    HostTensor::<f32, m![{ Chips }, C4SlotRows, 16]>::from_vec(local_w)
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap();

                let live_local: StrictLive =
                    HostTensor::<i32, m![{ Chips }, 1 # 8]>::from_vec(make_live(local_rows))
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap();
                let tail_live_local: StrictLive =
                    HostTensor::<i32, m![{ Chips }, 1 # 8]>::from_vec(make_live(tail_local_rows))
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap();

                let mut task_us = Vec::new();
                let mut host_us = Vec::new();
                for step in 0..(warmup + iters) {
                    HostTensor::<bf16, m![{ Chips }, C4LocalRows, C4Streams, C4Hidden]>::from_vec(
                        init_streams.clone(),
                    )
                    .to_hbm(&mut device.pdma)
                    .output(&mut state.streams)
                    .await
                    .unwrap();
                    HostTensor::<
                        f8e4m3,
                        m![{ Chips }, { Symbol<Pieces<C4LocalRows, 4>> }, C4OLora],
                    >::from_vec(vec![
                        f8e4m3::from_f32(0.0);
                        NUM_CHIPS * 4 * C4LocalRows::SIZE * C4OLora::SIZE
                    ])
                    .to_hbm(&mut device.pdma)
                    .output(&mut state.ar_olora_fp8)
                    .await
                    .unwrap();
                    HostTensor::<i32, m![{ Chips }, C4LocalRows / 128, C4FullBlocks, Rw, Kblk / 32]>::from_vec(
                        blk_off_vec.clone(),
                    )
                    .to_hbm(&mut device.pdma)
                    .output(&mut state.c4_block_offsets)
                    .await
                    .unwrap();

                    spans.lock().unwrap().clear();
                    let ts = Instant::now();
                    launch(
                        dsv4_tp4_strict_43l_tail,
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
                            &cand_kv_pages,
                            &token_ids,
                            &swa_plan,
                            &c4h_plan,
                            &c128_plan,
                            &c4_plan,
                            &moe_weights,
                            &live_local,
                            &tail_live_local,
                        ),
                    )
                    .await
                    .expect("launch 43L+Tail");
                    let h_us = ts.elapsed().as_secs_f64() * 1e6;
                    let cap = spans.lock().unwrap().clone();
                    if step >= warmup {
                        host_us.push(h_us);
                        if let Some(tu) = task_us_from_spans(&cap) {
                            task_us.push(tu);
                        }
                        if step + 1 == warmup + iters
                            && let Some(ref td) = trace_dir
                        {
                            write_trace(
                                &Path::new(td).join(format!("strict43l_{suite_name}_{case_name}.tsv")),
                                &cap,
                            );
                        }
                    }
                }

                let task_ms = if task_us.is_empty() {
                    0.0
                } else {
                    median(&task_us) / 1e3
                };
                let host_ms = median(&host_us) / 1e3;
                println!(
                    "SUMMARY suite={suite_name} cell={case_name} local={local_rows} global={global_rows} tail_global={tail_global_rows} task_ms={task_ms:.3} avg_layer_ms={:.3} host_ms={host_ms:.3}",
                    task_ms / 43.0
                );

                let out_streams = state
                    .streams
                    .to_host::<m![{ Chips }, C4LocalRows, C4Streams, C4Hidden]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                check_streams(
                    &format!("{suite_name}_{case_name}"),
                    &out_streams,
                    local_rows,
                    !is_skewed,
                );

                let out_tail = state
                    .tail_global_max
                    .to_host::<m![{ Chips }, { Symbol<Pieces<MaxTailLocal, 4>> }]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                let out_tail_id = state
                    .tail_global_argmax
                    .to_host::<m![{ Chips }, { Symbol<Pieces<MaxTailLocal, 4>> }]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                let out_tail_fp8 = state
                    .tail_global_fp8
                    .to_host::<m![{ Chips }, { Symbol<Pieces<MaxTailLocal, 4>> }, C4Hidden]>(
                        &mut device.pdma,
                    )
                    .await
                    .unwrap()
                    .into_vec();
                check_tail(
                    &format!("{suite_name}_{case_name}"),
                    &out_tail,
                    &out_tail_id,
                    &out_tail_fp8,
                    tail_local_rows,
                );

                let out_hash_ids = state
                    .hash_route_ids
                    .to_host::<m![{ Chips }, C4LocalRows, C4SlotsPerRow, 1 # 2]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                let out_hash_w = state
                    .hash_route_weights
                    .to_host::<m![{ Chips }, C4LocalRows, C4SlotsPerRow, 1 # 2]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                let out_router_logits = state
                    .router_logits
                    .to_host::<m![{ Chips }, C4LocalRows, C4Experts]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                let out_routed_ids = state
                    .routed_ids
                    .to_host::<m![{ Chips }, C4LocalRows, C4SlotsPerRow, 1 # 2]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                let out_routed_w = state
                    .routed_weights
                    .to_host::<m![{ Chips }, C4LocalRows, C4SlotsPerRow, 1 # 2]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                let out_c4_offsets = state
                    .c4_block_offsets
                    .to_host::<m![{ Chips }, C4LocalRows / 128, C4FullBlocks, Rw, Kblk / 32]>(
                        &mut device.pdma,
                    )
                    .await
                    .unwrap()
                    .into_vec();
                check_routers_and_topk(
                    &format!("{suite_name}_{case_name}"),
                    &token_ids_vec,
                    &hash_table_flat,
                    &out_hash_ids,
                    &out_hash_w,
                    &out_router_logits,
                    &router_bias_1l,
                    &out_routed_ids,
                    &out_routed_w,
                    &out_c4_offsets,
                    local_rows,
                    !is_skewed,
                );
            }
        }
    });
}
