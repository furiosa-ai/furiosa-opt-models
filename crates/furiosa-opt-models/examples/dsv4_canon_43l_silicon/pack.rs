//! Parallel packing helpers for real `REAP64` checkpoint tensors (`41,500` tensors).

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use furiosa_opt_std::prelude::*;
use half::bf16 as HalfBf16;
use memmap2::Mmap;

pub struct MmapCkpt {
    maps: Vec<Mmap>,
    index: HashMap<String, (usize, usize, usize)>,
}

impl MmapCkpt {
    pub fn open(dir: &Path) -> Self {
        let mut shard_names: Vec<String> = std::fs::read_dir(dir)
            .unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()))
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.ends_with(".safetensors"))
            .collect();
        shard_names.sort();
        let mut maps = Vec::with_capacity(shard_names.len());
        let mut index = HashMap::with_capacity(42_000);
        for (si, name) in shard_names.iter().enumerate() {
            let file = File::open(dir.join(name)).unwrap();
            let mmap = unsafe { Mmap::map(&file).unwrap() };
            let hdr_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
            let base = 8 + hdr_len;
            let hdr: serde_json::Value = serde_json::from_slice(&mmap[8..base]).unwrap();
            for (k, v) in hdr.as_object().unwrap() {
                if k == "__metadata__" {
                    continue;
                }
                let offs = v["data_offsets"].as_array().unwrap();
                let s = base + offs[0].as_u64().unwrap() as usize;
                let e = base + offs[1].as_u64().unwrap() as usize;
                index.insert(k.clone(), (si, s, e));
            }
            maps.push(mmap);
        }
        Self { maps, index }
    }

    pub fn raw(&self, name: &str) -> &[u8] {
        let &(si, s, e) = self
            .index
            .get(name)
            .unwrap_or_else(|| panic!("missing checkpoint tensor: {name}"));
        &self.maps[si][s..e]
    }
}

pub const NUM_CHIPS: usize = 4;
pub const HIDDEN: usize = 4096;
pub const INTER: usize = 2048;
pub const HEAD_DIM: usize = 512;
pub const REAL_VOCAB: usize = 129_280;
pub const PAD_VOCAB: usize = 131_072;
pub const HEAD_SHARD: usize = 32_768;
pub const GU_EXPERT_BYTES: usize = 64 * 37 * 1024;
pub const DN_EXPERT_BYTES: usize = 8 * 8 * 18 * 1024;
pub const UNSCALED_LAYER: usize = 42;

pub fn par<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(48)
        .min(n.max(1));
    let mut out: Vec<Option<T>> = (0..n).map(|_| None).collect();
    let chunk = n.div_ceil(threads);
    std::thread::scope(|s| {
        for (ti, slot) in out.chunks_mut(chunk).enumerate() {
            let base = ti * chunk;
            let f_ref = &f;
            s.spawn(move || {
                for (i, dst) in slot.iter_mut().enumerate() {
                    *dst = Some(f_ref(base + i));
                }
            });
        }
    });
    out.into_iter().map(Option::unwrap).collect()
}

pub fn raw<'a>(cp: &'a MmapCkpt, name: &str) -> &'a [u8] {
    cp.raw(name)
}

pub fn to_bf16(x: f32) -> u16 {
    HalfBf16::from_f32(x).to_bits()
}

pub fn bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub fn bytes_to_u16(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

pub fn u16_to_bytes(v: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

pub fn f32_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

pub fn i32_to_bytes(v: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

pub fn rrope_row(width: usize, c: usize) -> usize {
    let d = width - 64;
    if c < d {
        c
    } else if c - d < 32 {
        d + 2 * (c - d)
    } else {
        d + 2 * (c - d - 32) + 1
    }
}

pub fn deinterleave_rows(src: &[u8], n_heads: usize, head_dim: usize, in_d: usize) -> Vec<u8> {
    let mut out = vec![0u8; src.len()];
    for h in 0..n_heads {
        for c in 0..head_dim {
            let sr = h * head_dim + rrope_row(head_dim, c);
            let dr = h * head_dim + c;
            out[dr * in_d..(dr + 1) * in_d].copy_from_slice(&src[sr * in_d..(sr + 1) * in_d]);
        }
    }
    out
}

pub fn deinterleave_cols(src: &[u8], out_d: usize, n_heads: usize, head_dim: usize) -> Vec<u8> {
    let in_d = n_heads * head_dim;
    let mut out = vec![0u8; src.len()];
    for r in 0..out_d {
        for h in 0..n_heads {
            for c in 0..head_dim {
                let sc = h * head_dim + rrope_row(head_dim, c);
                let dc = h * head_dim + c;
                out[r * in_d + dc] = src[r * in_d + sc];
            }
        }
    }
    out
}

pub fn pack_fp8_w(src: &[u8], out_d: usize, in_d: usize) -> Vec<u8> {
    let (nb, kb) = (out_d / 128, in_d / 128);
    let mut dst = vec![0u8; out_d * in_d];
    for n in 0..nb {
        for k in 0..kb {
            for no in 0..128 {
                let s = (n * 128 + no) * in_d + k * 128;
                let d = ((n * kb + k) * 128 + no) * 128;
                dst[d..d + 128].copy_from_slice(&src[s..s + 128]);
            }
        }
    }
    dst
}

pub fn pack_fp8_s(raw_ue8m0: &[u8], out_d: usize, in_d: usize) -> Vec<u8> {
    let n = (out_d / 128) * (in_d / 128);
    let mut dst = vec![0.0_f32; n * 8];
    for i in 0..n {
        let sc = f32::from_bits((raw_ue8m0[i] as u32) << 23);
        dst[i * 8..i * 8 + 8].fill(sc);
    }
    f32_to_bytes(&dst)
}

pub fn pack_bf16_u16(src: &[u16], out_d: usize, in_d: usize) -> Vec<u8> {
    let kb = in_d / 32;
    let mut dst = vec![0u16; out_d * in_d];
    for k in 0..kb {
        for o in 0..out_d {
            let s = o * in_d + k * 32;
            let d = (k * out_d + o) * 32;
            dst[d..d + 32].copy_from_slice(&src[s..s + 32]);
        }
    }
    u16_to_bytes(&dst)
}

pub fn pack_bf16_f32(src: &[f32], out_d: usize, in_d: usize) -> Vec<u8> {
    let u16s: Vec<u16> = src.iter().map(|&v| to_bf16(v)).collect();
    pack_bf16_u16(&u16s, out_d, in_d)
}

pub fn eighth_rne(code: u8) -> u8 {
    let (sign, exp, man) = (code & 0x80, (code >> 3) & 15, code & 7);
    if exp >= 4 {
        return sign | ((exp - 3) << 3) | man;
    }
    if exp == 0 {
        return sign | u8::from(man > 4);
    }
    let sig = 8 | man;
    let sh = 4 - exp;
    let q = sig >> sh;
    let rem = sig & ((1 << sh) - 1);
    let half = 1 << (sh - 1);
    sign | (q + u8::from(rem > half || (rem == half && (q & 1) == 1)))
}

pub fn rope_tables(
    positions: &[i32],
    dim_full: usize,
    is_cmp: bool,
    conj: bool,
) -> (Vec<f32>, Vec<f32>) {
    let n_slices = dim_full / 128;
    let half = dim_full / 2;
    let base: f64 = if is_cmp { 160000.0 } else { 10000.0 };
    let mut freqs = [0.0_f32; 32];
    for i in 0..32 {
        freqs[i] = 1.0 / (base as f32).powf((2 * i) as f32 / 64.0);
    }
    if is_cmp {
        let orig = 65536.0_f64;
        let factor = 16.0_f32;
        let corr =
            |r: f64| 64.0 * (orig / (r * 2.0 * std::f64::consts::PI)).ln() / (2.0 * base.ln());
        let low = corr(32.0).floor().max(0.0) as f32;
        let high = corr(1.0).ceil().min(63.0) as f32;
        for (i, f) in freqs.iter_mut().enumerate() {
            let smooth = 1.0 - ((i as f32 - low) / (high - low)).clamp(0.0, 1.0);
            *f = *f / factor * (1.0 - smooth) + *f * smooth;
        }
    }
    let mut lco = vec![0.0_f32; positions.len() * half];
    let mut rco = vec![0.0_f32; positions.len() * half];
    for (r, &pos) in positions.iter().enumerate() {
        for sl in 0..n_slices {
            let off = r * half + sl * 64;
            if sl + 1 < n_slices {
                for i in 0..32 {
                    lco[off + i] = 1.0;
                    rco[off + 32 + i] = 1.0;
                }
            } else {
                for i in 0..32 {
                    let ang = pos as f32 * freqs[i];
                    let (mut s, c) = ang.sin_cos();
                    if conj {
                        s = -s;
                    }
                    lco[off + i] = c;
                    lco[off + 32 + i] = s;
                    rco[off + i] = -s;
                    rco[off + 32 + i] = c;
                }
            }
        }
    }
    (lco, rco)
}

pub fn hadamard_128() -> Vec<u8> {
    let inv = 1.0_f32 / (128.0_f32).sqrt();
    let mut out = vec![0u16; 128 * 128];
    for r in 0..128usize {
        for c in 0..128usize {
            let s = if (r & c).count_ones() & 1 == 0 {
                inv
            } else {
                -inv
            };
            out[r * 128 + c] = to_bf16(s);
        }
    }
    u16_to_bytes(&out)
}

pub async fn upload_zero_rep<D: Scalar, E: M>(
    device: &mut Device,
) -> HbmTensor<D, furiosa_opt_models::models::decoder::attention::deepseek_v4::Chips, E> {
    let bytes = D::size_in_bytes_from_length(E::SIZE);
    let host = HostBuffer::zero(NUM_CHIPS * bytes);
    let mut buf = HbmBuffer::alloc(device, bytes).expect("HbmBuffer::alloc");
    device
        .pdma
        .to_hbm([(host.slice(..).unwrap(), buf.slice_mut(.., ..).unwrap())])
        .await
        .unwrap();
    HbmTensor::try_from(buf).unwrap()
}

pub async fn upload_bytes_rep<D: Scalar, E: M>(
    device: &mut Device,
    per_chip: &[u8],
) -> HbmTensor<D, furiosa_opt_models::models::decoder::attention::deepseek_v4::Chips, E> {
    let bytes = per_chip.len();
    assert_eq!(bytes, D::size_in_bytes_from_length(E::SIZE));
    let mut host = HostBuffer::zero(NUM_CHIPS * bytes);
    for c in 0..NUM_CHIPS {
        host[c * bytes..(c + 1) * bytes].copy_from_slice(per_chip);
    }
    let mut buf = HbmBuffer::alloc(device, bytes).expect("HbmBuffer::alloc");
    device
        .pdma
        .to_hbm([(host.slice(..).unwrap(), buf.slice_mut(.., ..).unwrap())])
        .await
        .unwrap();
    HbmTensor::try_from(buf).unwrap()
}

pub async fn upload_bytes_sharded<D: Scalar, E: M>(
    device: &mut Device,
    per_chip: &[Vec<u8>; NUM_CHIPS],
) -> HbmTensor<D, furiosa_opt_models::models::decoder::attention::deepseek_v4::Chips, E> {
    let bytes = per_chip[0].len();
    assert_eq!(bytes, D::size_in_bytes_from_length(E::SIZE));
    let mut host = HostBuffer::zero(NUM_CHIPS * bytes);
    for c in 0..NUM_CHIPS {
        assert_eq!(per_chip[c].len(), bytes);
        host[c * bytes..(c + 1) * bytes].copy_from_slice(&per_chip[c]);
    }
    let mut buf = HbmBuffer::alloc(device, bytes).expect("HbmBuffer::alloc");
    device
        .pdma
        .to_hbm([(host.slice(..).unwrap(), buf.slice_mut(.., ..).unwrap())])
        .await
        .unwrap();
    HbmTensor::try_from(buf).unwrap()
}
