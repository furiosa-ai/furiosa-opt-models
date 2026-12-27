//! Synthetic FP8 checkpoint, launch cells and their device state.

use furiosa_opt_kernels::models::decoder::catalog::{Head, KvHeads};
use furiosa_opt_kernels::models::decoder::qwen3::fp8::{
    Capacity, DEPTH, DownCodes, Groups, Hidden, Intermediate, KvCodes, MlpCodes, OCodes, QCodes,
    QWidth, Reach, Sequences, Stack, Waves, Windows, Work,
};
use furiosa_opt_kernels::modules::generic::Named;
use furiosa_opt_kernels::modules::{
    attention::{Attention, KeyValue, NormalizedQkv, Positioned, Projection},
    feedforward::glu::Glu,
    transformer::PreNorm,
};
use furiosa_opt_kernels::ops::functional::activation::Silu;
use furiosa_opt_kernels::ops::functional::activation::elementwise::add::Add;
use furiosa_opt_kernels::ops::functional::activation::elementwise::multiply::Multiply;
use furiosa_opt_kernels::ops::functional::attention;
use furiosa_opt_kernels::ops::functional::attention::full::paged::{self, Plan, Tiling, chunks};
use furiosa_opt_kernels::ops::functional::attention::table::FIELDS;
use furiosa_opt_kernels::ops::functional::embedding::gather::Gather;
use furiosa_opt_kernels::ops::functional::embedding::scatter::Scatter;
use furiosa_opt_kernels::ops::functional::normalization::RmsNorm;
use furiosa_opt_kernels::ops::functional::rotary::{Rotary, Rotation};
use furiosa_opt_kernels::tensor::{
    Weight,
    cache::{Block, Blocks},
    memory::StackedTensor,
    parallel::Chip,
    quant::scaled::{Fp8Channel, Scaled},
    scalar::Value,
};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, HostBufferSlice};

pub const HIDDEN: usize = 4096;
pub const INTER: usize = 12288;
pub const KV_HEADS: usize = 8;
pub const GROUPS: usize = 4;
pub const Q_HEADS: usize = KV_HEADS * GROUPS;
pub const HEAD_DIM: usize = 128;
pub const ROPE_THETA: f64 = 1_000_000.0;
pub const EPS: f64 = 1e-6;

#[derive(Clone, Copy)]
pub struct CellSpec {
    pub name: &'static str,
    pub live: usize,
    pub ctx: usize,
    pub history: usize,
    pub is_decode: bool,
    pub headline: bool,
    pub gist_ms: f64,
    pub floor_ms: f64,
    pub sample_rows: &'static [usize],
}

pub const CELLS: [CellSpec; 12] = [
    CellSpec {
        name: "D1@1K",
        live: 1,
        ctx: 1024,
        history: 0,
        is_decode: true,
        headline: true,
        gist_ms: 8.67,
        floor_ms: 6.71,
        sample_rows: &[0],
    },
    CellSpec {
        name: "D8@1K",
        live: 8,
        ctx: 1024,
        history: 0,
        is_decode: true,
        headline: false,
        gist_ms: 9.65,
        floor_ms: 7.57,
        sample_rows: &[0, 7],
    },
    CellSpec {
        name: "D32@1K",
        live: 32,
        ctx: 1024,
        history: 0,
        is_decode: true,
        headline: false,
        gist_ms: 14.01,
        floor_ms: 10.52,
        sample_rows: &[0, 31],
    },
    CellSpec {
        name: "D64(25k)",
        live: 64,
        ctx: 25,
        history: 0,
        is_decode: true,
        headline: false,
        gist_ms: 10.54,
        floor_ms: 6.78,
        sample_rows: &[0, 63],
    },
    CellSpec {
        name: "D128(25k)",
        live: 128,
        ctx: 25,
        history: 0,
        is_decode: true,
        headline: false,
        gist_ms: 12.36,
        floor_ms: 6.98,
        sample_rows: &[0, 127],
    },
    CellSpec {
        name: "D128@1K",
        live: 128,
        ctx: 1024,
        history: 0,
        is_decode: true,
        headline: false,
        gist_ms: 29.18,
        floor_ms: 22.34,
        sample_rows: &[0, 127],
    },
    CellSpec {
        name: "D1@4K",
        live: 1,
        ctx: 4096,
        history: 0,
        is_decode: true,
        headline: false,
        gist_ms: 9.06,
        floor_ms: 7.07,
        sample_rows: &[0],
    },
    CellSpec {
        name: "D32@4K",
        live: 32,
        ctx: 4096,
        history: 0,
        is_decode: true,
        headline: true,
        gist_ms: 25.48,
        floor_ms: 22.15,
        sample_rows: &[0, 31],
    },
    CellSpec {
        name: "D1@16K",
        live: 1,
        ctx: 16384,
        history: 0,
        is_decode: true,
        headline: false,
        gist_ms: 10.64,
        floor_ms: 8.52,
        sample_rows: &[0],
    },
    CellSpec {
        name: "P128",
        live: 128,
        ctx: 128,
        history: 0,
        is_decode: false,
        headline: true,
        gist_ms: 11.70,
        floor_ms: 6.60,
        sample_rows: &[0, 15, 64, 127],
    },
    CellSpec {
        name: "P1024",
        live: 1024,
        ctx: 1024,
        history: 0,
        is_decode: false,
        headline: true,
        gist_ms: 51.60,
        floor_ms: 28.66,
        sample_rows: &[0, 15, 64, 511, 1023],
    },
    CellSpec {
        name: "P1024+1K",
        live: 1024,
        ctx: 2048,
        history: 1024,
        is_decode: false,
        headline: false,
        gist_ms: 55.88,
        floor_ms: 31.05,
        sample_rows: &[0, 15, 64, 511, 1023],
    },
];

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
}

pub struct SynthWeight {
    pub codes: Vec<f8e4m3>,
    pub scales: Vec<f32>,
    pub out_dim: usize,
    pub in_dim: usize,
}

impl SynthWeight {
    fn generate(seed: u64, out_dim: usize, in_dim: usize, std: f32) -> Self {
        let mut rng = Rng::new(seed);
        let scales: Vec<f32> = (0..out_dim)
            .map(|_| (std / 448.0) * (0.75 + 0.5 * ((rng.next_u64() & 0xff) as f32 / 255.0)))
            .collect();
        let codes: Vec<f8e4m3> = (0..out_dim * in_dim)
            .map(|_| f8e4m3::from_f32(rng.next_f32(224.0)))
            .collect();
        Self {
            codes,
            scales,
            out_dim,
            in_dim,
        }
    }

    pub fn dequant_all(&self) -> Vec<f64> {
        let mut out = vec![0.0f64; self.out_dim * self.in_dim];
        for row in 0..self.out_dim {
            let sc = f64::from(self.scales[row]);
            let base = row * self.in_dim;
            for j in 0..self.in_dim {
                out[base + j] = (self.codes[base + j].to_f32() as f64) * sc;
            }
        }
        out
    }
}

pub struct SynthLayer {
    pub in_norm: Vec<bf16>,
    pub post_norm: Vec<bf16>,
    pub q_norm: Vec<bf16>,
    pub k_norm: Vec<bf16>,
    pub q: SynthWeight,
    pub k: SynthWeight,
    pub v: SynthWeight,
    pub o: SynthWeight,
    pub gate: SynthWeight,
    pub up: SynthWeight,
    pub down: SynthWeight,
}

impl SynthLayer {
    pub fn generate(layer: usize) -> Self {
        let s = |tag: u64| 0x9e37_79b9_7f4a_7c15u64.wrapping_mul((layer as u64 + 1) * 17 + tag);
        let mk_norm = |seed: u64, len: usize| -> Vec<bf16> {
            let mut rng = Rng::new(seed);
            (0..len)
                .map(|_| bf16::from_f32(1.0 + rng.next_f32(0.1)))
                .collect()
        };
        let inv_h = (1.0 / (HIDDEN as f32).sqrt()) * 0.5;
        let inv_i = (1.0 / (INTER as f32).sqrt()) * 0.5;
        Self {
            in_norm: mk_norm(s(1), HIDDEN),
            post_norm: mk_norm(s(2), HIDDEN),
            q_norm: mk_norm(s(3), HEAD_DIM),
            k_norm: mk_norm(s(4), HEAD_DIM),
            q: SynthWeight::generate(s(5), HIDDEN, HIDDEN, inv_h),
            k: SynthWeight::generate(s(6), KV_HEADS * HEAD_DIM, HIDDEN, inv_h),
            v: SynthWeight::generate(s(7), KV_HEADS * HEAD_DIM, HIDDEN, inv_h),
            o: SynthWeight::generate(s(8), HIDDEN, HIDDEN, inv_h),
            gate: SynthWeight::generate(s(9), INTER, HIDDEN, inv_h),
            up: SynthWeight::generate(s(10), INTER, HIDDEN, inv_h),
            down: SynthWeight::generate(s(11), HIDDEN, INTER, inv_i),
        }
    }
}

pub fn synth_inputs(rows: usize) -> Vec<bf16> {
    let mut rng = Rng::new(0x1234_5678_9abc_def0);
    (0..rows * HIDDEN)
        .map(|_| bf16::from_f32(rng.next_f32(0.5)))
        .collect()
}

pub fn synth_kv_block(layer: usize, blk: usize) -> Vec<bf16> {
    let elems = Block::SIZE * 2 * KV_HEADS * HEAD_DIM;
    let mut rng =
        Rng::new(0x517c_c1b7_2722_0a95u64.wrapping_mul((layer as u64 + 1) * 1009 + blk as u64 + 1));
    (0..elems)
        .map(|_| bf16::from_f32(rng.next_f32(0.25)))
        .collect()
}

pub fn rope_tables(positions: &[usize]) -> (Vec<bf16>, Vec<bf16>) {
    let half = HEAD_DIM / 2;
    let mut low = vec![bf16::from_f32(0.0); Capacity::SIZE * HEAD_DIM];
    let mut high = vec![bf16::from_f32(0.0); Capacity::SIZE * HEAD_DIM];
    for (r, &pos) in positions.iter().enumerate() {
        let base = r * HEAD_DIM;
        for d in 0..half {
            let freq = 1.0 / ROPE_THETA.powf((2 * d) as f64 / HEAD_DIM as f64);
            let (s, c) = (pos as f64 * freq).sin_cos();
            low[base + d] = bf16::from_f32(c as f32);
            low[base + half + d] = bf16::from_f32(s as f32);
            high[base + d] = bf16::from_f32((-s) as f32);
            high[base + half + d] = bf16::from_f32(c as f32);
        }
    }
    (low, high)
}

pub async fn upload_hbm<D: MaterializableScalar, E: M + 'static>(
    device: &mut Device,
    data: Vec<D>,
) -> HbmTensor<D, Chip, E> {
    HostTensor::<D, E>::from_vec(data)
        .to_hbm::<Chip, E>(&mut device.pdma)
        .await
        .expect("upload_hbm")
}

async fn upload_stacked<D, SrcE, DstE, const L: usize>(
    device: &mut Device,
    layers: Vec<Vec<D>>,
) -> StackedTensor<D, Chip, DstE, L>
where
    D: MaterializableScalar + Copy + Send + Sync + 'static,
    SrcE: M + 'static,
    DstE: M + 'static,
{
    let layer_bytes = HbmTensor::<D, Chip, DstE>::size();
    let backing = HbmBuffer::alloc(device, layer_bytes * L).expect("alloc stacked");
    for (idx, values) in layers.into_iter().enumerate() {
        let host: HostTensor<D, DstE> = HostTensor::<D, SrcE>::from_vec(values)
            .into_inner()
            .transpose::<DstE>(true)
            .into();
        let mut dst = HbmTensor::<D, Chip, DstE>::try_from(
            backing
                .alias(idx * layer_bytes..(idx + 1) * layer_bytes)
                .expect("alias layer"),
        )
        .expect("layer HbmTensor");
        host.to_hbm::<Chip, DstE>(&mut device.pdma)
            .output(&mut dst)
            .await
            .expect("upload layer");
    }
    StackedTensor::try_from(backing).expect("the stack holds every layer")
}

pub async fn build_stack(device: &mut Device, layers: &[SynthLayer]) -> Stack<DEPTH> {
    let in_norm = upload_stacked::<bf16, m![Hidden], m![Hidden], DEPTH>(
        device,
        layers.iter().map(|l| l.in_norm.clone()).collect(),
    )
    .await;
    let post_norm = upload_stacked::<bf16, m![Hidden], m![Hidden], DEPTH>(
        device,
        layers.iter().map(|l| l.post_norm.clone()).collect(),
    )
    .await;
    let q_norm = upload_stacked::<bf16, m![Head], m![Head], DEPTH>(
        device,
        layers.iter().map(|l| l.q_norm.clone()).collect(),
    )
    .await;
    let k_norm = upload_stacked::<bf16, m![Head], m![Head], DEPTH>(
        device,
        layers.iter().map(|l| l.k_norm.clone()).collect(),
    )
    .await;

    let q_codes = upload_stacked::<f8e4m3, m![KvHeads, Groups, Head, Hidden], QCodes, DEPTH>(
        device,
        layers.iter().map(|l| l.q.codes.clone()).collect(),
    )
    .await;
    let q_scales =
        upload_stacked::<f32, m![KvHeads, Groups, Head], m![KvHeads, Groups, Head], DEPTH>(
            device,
            layers.iter().map(|l| l.q.scales.clone()).collect(),
        )
        .await;

    let k_codes = upload_stacked::<f8e4m3, m![KvHeads, Head, Hidden], KvCodes, DEPTH>(
        device,
        layers.iter().map(|l| l.k.codes.clone()).collect(),
    )
    .await;
    let k_scales = upload_stacked::<f32, m![KvHeads, Head], m![KvHeads, Head], DEPTH>(
        device,
        layers.iter().map(|l| l.k.scales.clone()).collect(),
    )
    .await;

    let v_codes = upload_stacked::<f8e4m3, m![KvHeads, Head, Hidden], KvCodes, DEPTH>(
        device,
        layers.iter().map(|l| l.v.codes.clone()).collect(),
    )
    .await;
    let v_scales = upload_stacked::<f32, m![KvHeads, Head], m![KvHeads, Head], DEPTH>(
        device,
        layers.iter().map(|l| l.v.scales.clone()).collect(),
    )
    .await;

    let o_codes = upload_stacked::<f8e4m3, m![Hidden, QWidth], OCodes, DEPTH>(
        device,
        layers.iter().map(|l| l.o.codes.clone()).collect(),
    )
    .await;
    let o_scales = upload_stacked::<f32, m![Hidden], m![Hidden], DEPTH>(
        device,
        layers.iter().map(|l| l.o.scales.clone()).collect(),
    )
    .await;

    let g_codes = upload_stacked::<f8e4m3, m![Intermediate, Hidden], MlpCodes, DEPTH>(
        device,
        layers.iter().map(|l| l.gate.codes.clone()).collect(),
    )
    .await;
    let g_scales = upload_stacked::<f32, m![Intermediate], m![Intermediate], DEPTH>(
        device,
        layers.iter().map(|l| l.gate.scales.clone()).collect(),
    )
    .await;

    let u_codes = upload_stacked::<f8e4m3, m![Intermediate, Hidden], MlpCodes, DEPTH>(
        device,
        layers.iter().map(|l| l.up.codes.clone()).collect(),
    )
    .await;
    let u_scales = upload_stacked::<f32, m![Intermediate], m![Intermediate], DEPTH>(
        device,
        layers.iter().map(|l| l.up.scales.clone()).collect(),
    )
    .await;

    let d_codes = upload_stacked::<f8e4m3, m![Hidden, Intermediate], DownCodes, DEPTH>(
        device,
        layers.iter().map(|l| l.down.codes.clone()).collect(),
    )
    .await;
    let d_scales = upload_stacked::<f32, m![Hidden], m![Hidden], DEPTH>(
        device,
        layers.iter().map(|l| l.down.scales.clone()).collect(),
    )
    .await;

    PreNorm {
        input_layernorm: RmsNorm::new(Weight::new(in_norm)),
        self_attn: Attention {
            qkv: Positioned {
                projection: NormalizedQkv {
                    projection: Projection {
                        query: Named(Scaled::<_, _, Fp8Channel>::new(q_codes, q_scales)),
                        key: Named(Scaled::<_, _, Fp8Channel>::new(k_codes, k_scales)),
                        value: Named(Scaled::<_, _, Fp8Channel>::new(v_codes, v_scales)),
                    },
                    query_norm: Named(RmsNorm::new(Weight::new(q_norm))),
                    key_norm: Named(RmsNorm::new(Weight::new(k_norm))),
                },
                positions: Rotary::new(),
            },
            cache: KeyValue {
                write: Scatter,
                read: Gather,
            },
            attend: attention::Attention::default(),
            output: Named(Scaled::<_, _, Fp8Channel>::new(o_codes, o_scales)),
        },
        attention_add: Add,
        post_attention_layernorm: RmsNorm::new(Weight::new(post_norm)),
        mlp: Glu {
            gate_proj: Scaled::<_, _, Fp8Channel>::new(g_codes, g_scales),
            activation: Silu,
            up_proj: Scaled::<_, _, Fp8Channel>::new(u_codes, u_scales),
            multiply: Multiply,
            down_proj: Scaled::<_, _, Fp8Channel>::new(d_codes, d_scales),
        },
        mlp_add: Add,
    }
}

async fn place_words(device: &mut Device, arrays: Vec<(Vec<i32>, usize)>) -> Vec<HbmBuffer> {
    let mut out = Vec::with_capacity(arrays.len());
    for (words, capacity) in arrays {
        let mut padded = words;
        padded.resize(capacity, 0);
        let bytes: Vec<u8> = padded.iter().flat_map(|w| w.to_le_bytes()).collect();
        let buf = HbmBuffer::alloc(device, bytes.len()).expect("alloc work buffer");
        let mut target = buf.alias(0..bytes.len()).expect("alias work buffer");
        device
            .pdma
            .to_hbm([(HostBufferSlice::from(&bytes[..]), &mut target)])
            .await
            .expect("upload work buffer");
        out.push(buf);
    }
    out
}

pub async fn build_cell_state(
    device: &mut Device,
    cell: CellSpec,
    masks: &chunks::Masks<Windows>,
) -> (
    Value,
    Rotation<Head, Chip, Capacity>,
    Blocks<KvHeads, Head>,
    HbmTensor<i32, Chip, m![Reach]>,
    Work,
) {
    let rows_val = Value::from(upload_hbm::<i32, m![1]>(device, vec![cell.live as i32]).await);

    let positions: Vec<usize> = if cell.is_decode {
        vec![cell.ctx - 1; cell.live]
    } else {
        (0..cell.live).map(|r| cell.history + r).collect()
    };
    let (low_v, high_v) = rope_tables(&positions);
    let rotation = Rotation {
        low: upload_hbm::<bf16, m![Capacity, Head]>(device, low_v).await,
        high: upload_hbm::<bf16, m![Capacity, Head]>(device, high_v).await,
    };

    let blk_stride = Blocks::<KvHeads, Head>::BLOCK_STRIDE as usize;
    let row_stride = Blocks::<KvHeads, Head>::ROW_STRIDE;

    let (blocks_per_layer, full_blocks) = if cell.is_decode {
        let cached = cell.ctx - 1;
        let full = cached / Block::SIZE;
        (full + cell.live, full)
    } else {
        let hist_blks = cell.history / Block::SIZE;
        let fresh_blks = cell.live.div_ceil(Block::SIZE);
        (hist_blks + fresh_blks, hist_blks)
    };

    let layer_bytes = blocks_per_layer * blk_stride;
    let total_buf = HbmBuffer::alloc(device, layer_bytes * DEPTH).expect("alloc KV pool");
    let mut layer_bufs = Vec::with_capacity(DEPTH);
    for layer in 0..DEPTH {
        let mut raw_bytes = Vec::with_capacity(layer_bytes);
        for b in 0..blocks_per_layer {
            let blk = synth_kv_block(layer, b);
            for v in blk {
                raw_bytes.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
        let mut target = total_buf
            .alias(layer * layer_bytes..(layer + 1) * layer_bytes)
            .expect("slice layer kv pool");
        device
            .pdma
            .to_hbm([(HostBufferSlice::from(&raw_bytes[..]), &mut target)])
            .await
            .expect("upload layer kv pool");
        layer_bufs.push(target);
    }
    let blocks = Blocks::<KvHeads, Head>::from_buffers(layer_bufs).expect("Blocks::from_buffers");

    let mut slot_offsets = vec![0i32; Reach::SIZE];
    if cell.is_decode {
        let token_in_blk = (cell.ctx - 1) % Block::SIZE;
        for (r, slot) in slot_offsets.iter_mut().enumerate().take(cell.live) {
            let blk = full_blocks + r;
            *slot = blk as i32 * blk_stride as i32 + token_in_blk as i32 * row_stride;
        }
    } else {
        for (r, slot) in slot_offsets.iter_mut().enumerate().take(cell.live) {
            let blk = full_blocks + r / Block::SIZE;
            let token_in_blk = r % Block::SIZE;
            *slot = blk as i32 * blk_stride as i32 + token_in_blk as i32 * row_stride;
        }
    }
    let slots = upload_hbm::<i32, m![Reach]>(device, slot_offsets).await;

    let mut reads: Vec<(Vec<i32>, usize)> = Vec::new();
    if cell.is_decode {
        let used = cell.ctx.div_ceil(Block::SIZE);
        let mut segments: Vec<[i32; FIELDS]> = Vec::with_capacity(cell.live);
        let mut ids: Vec<i32> = Vec::new();
        for r in 0..cell.live {
            segments.push([
                r as i32,
                1,
                (cell.ctx - 1) as i32,
                ids.len() as i32,
                used as i32,
            ]);
            let pad_len = used.next_multiple_of(16);
            for b in 0..pad_len {
                let blk = if b < full_blocks { b } else { full_blocks + r };
                ids.push(blk as i32);
            }
        }
        let item_plan =
            Plan::new::<KvHeads, Groups, Head, Waves, Reach>(&segments, &ids, Tiling::Adaptive);
        reads.extend(item_plan.reads().map(|(s, w)| (s.to_vec(), w)));
        let chunk_plan = chunks::Plan::<Windows>::new::<Sequences>();
        reads.extend(chunk_plan.reads().expect("chunks reads"));
    } else {
        let item_plan =
            Plan::new::<KvHeads, Groups, Head, Waves, Reach>(&[], &[0; 16], Tiling::Adaptive);
        reads.extend(item_plan.reads().map(|(s, w)| (s.to_vec(), w)));
        let mut chunk_plan = chunks::Plan::<Windows>::new::<Sequences>();
        chunk_plan.count = 1;
        chunk_plan.q[0] = cell.live as i32;
        chunk_plan.h[0] = cell.history as i32;
        chunk_plan.start[0] = 0;
        for lane in &mut chunk_plan.lanes[..128] {
            *lane = cell.history as i32;
        }
        for b in 0..full_blocks {
            chunk_plan.tables[b] = (b * blk_stride) as i32;
        }
        reads.extend(chunk_plan.reads().expect("chunks reads"));
    }
    let mut bufs = place_words(device, reads).await.into_iter();
    let work =
        paged::Work::bind(|| Ok(bufs.next().expect("work buffer")), masks).expect("Work::bind");

    (rows_val, rotation, blocks, slots, work)
}
