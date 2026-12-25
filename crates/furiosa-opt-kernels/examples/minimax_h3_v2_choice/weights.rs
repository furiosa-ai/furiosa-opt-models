//! Checkpoint loading, deterministic inputs, and packing into the block's device layouts.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use furiosa_opt_kernels::models::diffusion::minimax_h3::joint_v2::{
    BlockWeights, Chip, HiddenHbm, RotHbm, TimeHbm, VisibleHbm,
};
use furiosa_opt_std::prelude::*;
use memmap2::Mmap;
use safetensors::SafeTensors;

pub const DEFAULT_CKPT_DIR: &str = "/root/ys/minimax-h3/hf/MiniMax-H3/FL2VA/transformer";
pub const CHIPS: usize = 4;
pub const WIDTH: usize = 5376;
pub const HEAD: usize = 128;
pub const ANGLES: usize = 48;
pub const REAL_HEADS: usize = 56;
pub const TIME_DIM: usize = 2688;
/// The time features, a one that carries the modulation bias, and padding.
const TIME_PAD: usize = 3072;
pub const INTER_DIM: usize = 14336;
pub const PATTERN_ROWS: usize = 251;
pub const LOCAL_CAP: usize = 10240;
const JOINED_CAP: usize = CHIPS * LOCAL_CAP;
const KEY_CAP: usize = 48640;
const SPAN: usize = 2560;
const ZERO: bf16 = bf16::from_bits(0);
const ONE: bf16 = bf16::from_bits(0x3f80);

/// One block's checkpoint tensors in BF16, with the first of its three modulation tables.
pub struct Checkpoint {
    pub adaln_weight: Vec<bf16>,
    pub adaln_bias: Vec<bf16>,
    pub norm1: Vec<bf16>,
    pub norm2: Vec<bf16>,
    pub qkv: Vec<bf16>,
    pub q_norm: Vec<bf16>,
    pub k_norm: Vec<bf16>,
    pub out_proj: Vec<bf16>,
    pub fc1: Vec<bf16>,
    pub fc2: Vec<bf16>,
}

fn read_bf16_tensor(
    ckpt_dir: &Path,
    weight_map: &HashMap<String, String>,
    name: &str,
) -> Result<Vec<bf16>, Box<dyn std::error::Error>> {
    let shard = weight_map
        .get(name)
        .ok_or_else(|| format!("tensor {name} not in index"))?;
    let file = File::open(ckpt_dir.join(shard))?;
    // SAFETY: safetensors shard files are immutable on disk during this process.
    let mmap = unsafe { Mmap::map(&file)? };
    let st = SafeTensors::deserialize(&mmap)?;
    let view = st.tensor(name)?;
    let bytes = view.data();
    let out: Vec<bf16> = bytes
        .chunks_exact(2)
        .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])))
        .collect();
    Ok(out)
}

pub fn load_block_weights(
    ckpt_dir: &Path,
    block_idx: usize,
) -> Result<Checkpoint, Box<dyn std::error::Error>> {
    let index_raw = std::fs::read_to_string(ckpt_dir.join("model.safetensors.index.json"))?;
    let index: serde_json::Value = serde_json::from_str(&index_raw)?;
    let mut weight_map = HashMap::new();
    if let Some(obj) = index.get("weight_map").and_then(|v| v.as_object()) {
        for (k, v) in obj {
            if let Some(s) = v.as_str() {
                weight_map.insert(k.clone(), s.to_owned());
            }
        }
    }
    let p = format!("blocks.{block_idx}");
    let full_adaln_w = read_bf16_tensor(
        ckpt_dir,
        &weight_map,
        &format!("{p}.adaln_proj.linear.weight"),
    )?;
    let full_adaln_b = read_bf16_tensor(
        ckpt_dir,
        &weight_map,
        &format!("{p}.adaln_proj.linear.bias"),
    )?;
    let mod0_rows = 6 * WIDTH;
    Ok(Checkpoint {
        adaln_weight: full_adaln_w[..mod0_rows * TIME_DIM].to_vec(),
        adaln_bias: full_adaln_b[..mod0_rows].to_vec(),
        norm1: read_bf16_tensor(ckpt_dir, &weight_map, &format!("{p}.norm1.weight"))?,
        norm2: read_bf16_tensor(ckpt_dir, &weight_map, &format!("{p}.norm2.weight"))?,
        qkv: read_bf16_tensor(ckpt_dir, &weight_map, &format!("{p}.attn.qkv_proj.weight"))?,
        q_norm: read_bf16_tensor(ckpt_dir, &weight_map, &format!("{p}.attn.q_norm.weight"))?,
        k_norm: read_bf16_tensor(ckpt_dir, &weight_map, &format!("{p}.attn.k_norm.weight"))?,
        out_proj: read_bf16_tensor(ckpt_dir, &weight_map, &format!("{p}.attn.out_proj.weight"))?,
        fc1: read_bf16_tensor(ckpt_dir, &weight_map, &format!("{p}.mlp.fc1.weight"))?,
        fc2: read_bf16_tensor(ckpt_dir, &weight_map, &format!("{p}.mlp.fc2.weight"))?,
    })
}

/// Deterministic rows in `[-0.75, 0.75)`; every joined row repeats one of them, at a period that
/// no row tile divides, so a misplaced tile shows in the output.
pub fn make_pattern_bank() -> Vec<bf16> {
    (0..PATTERN_ROWS)
        .flat_map(|r| {
            let mut s = ((r as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)) | 1;
            (0..WIDTH).map(move |_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                bf16::from_f32((((s & 0xffff) as f32 / 32768.0) - 1.0) * 0.75)
            })
        })
        .collect()
}

pub const fn pattern_index(chip: usize, local_row: usize) -> usize {
    (chip * 61 + local_row) % PATTERN_ROWS
}

/// `silu(t)` of a deterministic time embedding.
pub fn make_time_silu() -> Vec<bf16> {
    (0..TIME_DIM)
        .map(|i| {
            let t = (((i * 17 + 5) % 64) as f32 - 32.0) * 0.04;
            bf16::from_f32(t / (1.0 + (-t).exp()))
        })
        .collect()
}

/// Features a slice holds of a hidden row.
const PART: usize = 168;

/// Where a chip's hidden image holds part `part` of `row`: groups of 16 rows, part by part.
const fn part_offset(row: usize, part: usize) -> usize {
    ((row / 16 * (WIDTH / PART) + part) * 16 + row % 16) * PART
}

/// Row `row` of `chip` in a hidden image of all chips.
pub fn hidden_row(image: &[bf16], chip: usize, row: usize) -> Vec<bf16> {
    (0..WIDTH / PART)
        .flat_map(|part| &image[chip * LOCAL_CAP * WIDTH + part_offset(row, part)..][..PART])
        .copied()
        .collect()
}

/// Cosines and sines of 16 frequencies a `(t, h, w)` axis, with the identity for unrotated lanes.
pub fn make_rotation() -> (Vec<bf16>, Vec<bf16>) {
    let half = HEAD / 2;
    let mut cos = vec![ONE; JOINED_CAP * half];
    let mut sin = vec![ZERO; JOINED_CAP * half];
    for row in 0..JOINED_CAP {
        let position = [row / 1024, row / 32 % 32, row % 32];
        for angle in 0..ANGLES {
            let frequency = 10000.0_f64.powf(-((angle % 16) as f64) / 16.0);
            let (s, c) = (position[angle / 16] as f64 * frequency).sin_cos();
            cos[row * half + angle] = bf16::from_f32(c as f32);
            sin[row * half + angle] = bf16::from_f32(s as f32);
        }
    }
    (cos, sin)
}

/// Checkpoint channel at `lane` of a head whose rotated pairs sit across its two halves.
const fn head_channel(lane: usize) -> usize {
    let (half, lane) = (lane / 64, lane % 64);
    if lane < ANGLES {
        half * ANGLES + lane
    } else {
        2 * ANGLES + half * 16 + lane - ANGLES
    }
}

async fn upload<D: MaterializableScalar, E: M>(
    device: &mut Device,
    data: Vec<D>,
) -> Result<HbmTensor<D, Chip, E>, Error> {
    HostTensor::<D, Pair<Chip, E>>::from_vec(data)
        .to_hbm(&mut device.pdma)
        .await
}

/// The same image on every chip.
async fn replicate<D: MaterializableScalar, E: M>(
    device: &mut Device,
    image: &[D],
) -> Result<HbmTensor<D, Chip, E>, Error> {
    upload(device, image.repeat(CHIPS)).await
}

pub struct Inputs {
    pub hidden: HiddenHbm,
    pub time: TimeHbm,
    pub cos: RotHbm,
    pub sin: RotHbm,
    pub visible: VisibleHbm,
    pub local_rows: HbmTensor<i32, Chip, m![1]>,
    pub joined_rows: HbmTensor<i32, Chip, m![1]>,
}

/// Uploads one request of `local_rows` rows a chip. Rows past them hold NaN, so a read of
/// unowned capacity shows in the output.
pub async fn upload_inputs(device: &mut Device, local_rows: usize) -> Result<Inputs, Error> {
    let bank = make_pattern_bank();
    let mut hidden = vec![bf16::from_f32(f32::NAN); CHIPS * LOCAL_CAP * WIDTH];
    for chip in 0..CHIPS {
        for row in 0..local_rows {
            let values = &bank[pattern_index(chip, row) * WIDTH..][..WIDTH];
            for (part, values) in values.chunks_exact(PART).enumerate() {
                hidden[chip * LOCAL_CAP * WIDTH + part_offset(row, part)..][..PART]
                    .copy_from_slice(values);
            }
        }
    }
    let (cos, sin) = make_rotation();
    let joined = CHIPS * local_rows;
    let visible: Vec<bf16> = (0..KEY_CAP * 8)
        .map(|at| {
            let block = SPAN / 32;
            let (span, slice, key) = (at / (SPAN * 8), at / (block * 8) % 32, at % block);
            let row = span * SPAN + slice * block + key;
            let spans = joined.div_ceil(SPAN) / 2 * 2 + 1;
            if row < joined || span >= spans {
                ONE
            } else {
                ZERO
            }
        })
        .collect();
    let mut time = make_time_silu();
    time.push(ONE);
    time.resize(TIME_PAD, ZERO);
    Ok(Inputs {
        hidden: upload(device, hidden).await?,
        time: replicate(device, &time.repeat(8)).await?,
        cos: replicate(device, &cos).await?,
        sin: replicate(device, &sin).await?,
        visible: replicate(device, &visible).await?,
        local_rows: replicate(device, &[local_rows as i32]).await?,
        joined_rows: replicate(device, &[joined as i32]).await?,
    })
}

/// Visits every index of a row-major `shape` in order.
fn image<const N: usize>(
    shape: [usize; N],
    value: impl Fn([usize; N]) -> bf16 + Sync,
) -> Vec<bf16> {
    let total: usize = shape.iter().product();
    let mut out = vec![ZERO; total];
    let chunk = total.div_ceil(32);
    std::thread::scope(|s| {
        for (part, out) in out.chunks_mut(chunk).enumerate() {
            let value = &value;
            s.spawn(move || {
                for (offset, out) in out.iter_mut().enumerate() {
                    let mut flat = part * chunk + offset;
                    let mut index = [0; N];
                    for axis in (0..N).rev() {
                        index[axis] = flat % shape[axis];
                        flat /= shape[axis];
                    }
                    *out = value(index);
                }
            });
        }
    });
    out
}

pub async fn upload_model(device: &mut Device, w: &Checkpoint) -> Result<BlockWeights, Error> {
    let adaln = image(
        [CHIPS, 3, 2, 8, 32, 168, TIME_PAD / 32],
        |[chip, tile, cl, sl, k, row, e]| {
            let output = chip * 8064 + tile * 2688 + cl * 1344 + sl * 168 + row;
            match k * (TIME_PAD / 32) + e {
                feature @ 0..TIME_DIM => w.adaln_weight[output * TIME_DIM + feature],
                TIME_DIM => w.adaln_bias[output],
                _ => ZERO,
            }
        },
    );
    // Padded head `8 * c + s` is local head `2 * s + c`. A slice's 168 lanes are a whole head and
    // 40 lanes of the value heads that split; parts 7, 15, 23 and 31 hold a whole value head.
    let qkv_proj = image([CHIPS, 8, 32, 672, 168], |[chip, sl, k, lane, e]| {
        let (part, lane) = (sl * 4 + lane / 168, lane % 168);
        let (half, slot) = (part / 16, part % 16);
        let (kind, head, channel) = match lane {
            HEAD.. => {
                let split = slot * 40 + lane - HEAD;
                (2, 8 * half + split / HEAD, split % HEAD)
            }
            _ if slot % 8 == 7 => (2, 8 * half + 5 + slot / 8, lane),
            _ => (half, slot, head_channel(lane)),
        };
        let head = chip * 14 + 2 * (head % 8) + head / 8;
        w.qkv[((head * 3 + kind) * HEAD + channel) * WIDTH + k * 168 + e]
    });
    let head_norm =
        |norm: &[bf16]| -> Vec<bf16> { (0..HEAD).map(|lane| norm[head_channel(lane)]).collect() };
    let out_proj = image([8, 32, 672, 224], |[sl, k, row, e]| {
        w.out_proj[(sl * 672 + row) * REAL_HEADS * HEAD + k * 224 + e]
    });
    let mut gate_proj = Vec::new();
    let mut up_proj = Vec::new();
    for half in 0..2 {
        for (up, tiles) in [(0, &mut gate_proj), (1, &mut up_proj)] {
            let packed = image([2, 8, 32, 448, 168], |[pair, sl, k, row, e]| {
                let output = (2 * half + pair) * 3584 + sl * 448 + row;
                w.fc1[(up * INTER_DIM + output) * WIDTH + k * 168 + e]
            });
            tiles.push(replicate(device, &packed).await?);
        }
    }
    let mut down_proj = Vec::new();
    for half in 0..2 {
        let packed = image([8, 32, 672, 224], |[sl, k, row, e]| {
            w.fc2[(sl * 672 + row) * INTER_DIM + half * 7168 + k * 224 + e]
        });
        down_proj.push(replicate(device, &packed).await?);
    }
    Ok(BlockWeights {
        adaln: upload(device, adaln).await?,
        norm1: replicate(device, &w.norm1).await?,
        qkv_proj: upload(device, qkv_proj).await?,
        qk_norm: replicate(
            device,
            &[head_norm(&w.q_norm), head_norm(&w.k_norm)].concat(),
        )
        .await?,
        out_proj: replicate(device, &out_proj).await?,
        norm2: replicate(device, &w.norm2).await?,
        gate_proj: gate_proj
            .try_into()
            .unwrap_or_else(|_| unreachable!("two halves")),
        up_proj: up_proj
            .try_into()
            .unwrap_or_else(|_| unreachable!("two halves")),
        down_proj: down_proj
            .try_into()
            .unwrap_or_else(|_| unreachable!("two halves")),
    })
}
