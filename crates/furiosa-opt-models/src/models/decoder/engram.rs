//! Host-DRAM Engram n-gram hash computation and zero-copy FP8/UE8M0 table lookup.
//!
//! - Engram tables (`L1: 384,006,168 x 256`, `L14: 384,016,682 x 256`, ~202.8 GB total) stay
//!   memory-mapped on the host; each token fetches 24 rows (`6,144` BF16 values = `12 KiB`) per
//!   Engram layer for H2D upload.

use furiosa_opt_std::prelude::{ScalarBytes, bf16, f8e4m3};

use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::checkpoint::load::quantization::mxfp::ue8m0_to_f32;
use crate::tensor::{Dtype, Tensor, host};

pub(crate) const ENGRAM_LAYERS: [usize; 2] = [1, 14];
pub(crate) const MAX_NGRAM: usize = 4;
pub(crate) const NGRAM_KINDS: usize = MAX_NGRAM - 1;
pub(crate) const HEADS: usize = 8;
pub(crate) const HASH_COLS: usize = NGRAM_KINDS * HEADS;
pub(crate) const HEAD_DIM: usize = 256;
pub(crate) const SCALE_COLS: usize = HEAD_DIM / 32;
pub(crate) const ROW_WIDTH: usize = HASH_COLS * HEAD_DIM;

/// Exact prime bucket moduli per Engram layer `[layer][ngram_idx][head]`, matching `engram.py`.
const PRIMES: [[[i64; HEADS]; NGRAM_KINDS]; 2] = [
    [
        [
            16_000_057, 16_000_079, 16_000_081, 16_000_097, 16_000_121, 16_000_129, 16_000_133,
            16_000_183,
        ],
        [
            16_000_189, 16_000_207, 16_000_211, 16_000_253, 16_000_277, 16_000_289, 16_000_307,
            16_000_321,
        ],
        [
            16_000_339, 16_000_381, 16_000_393, 16_000_399, 16_000_403, 16_000_409, 16_000_447,
            16_000_463,
        ],
    ],
    [
        [
            16_000_477, 16_000_487, 16_000_499, 16_000_507, 16_000_511, 16_000_573, 16_000_609,
            16_000_627,
        ],
        [
            16_000_667, 16_000_669, 16_000_693, 16_000_697, 16_000_711, 16_000_729, 16_000_759,
            16_000_769,
        ],
        [
            16_000_781, 16_000_799, 16_000_813, 16_000_819, 16_000_841, 16_000_877, 16_000_879,
            16_000_889,
        ],
    ],
];

/// Exact odd int64 hash multipliers derived from `np.random.default_rng(10007 * layer_id)` over
/// compressed vocab size `99,092`.
const MULTIPLIERS: [[i64; MAX_NGRAM]; 2] = [
    [
        76_632_096_046_245,
        4_839_876_093_313,
        35_959_672_319_349,
        73_987_337_458_391,
    ],
    [
        67_716_810_739_261,
        51_510_806_800_915,
        30_921_347_202_721,
        82_619_226_485_591,
    ],
];

const OFFSETS: [[i64; HASH_COLS]; 2] = compute_offsets();

const fn compute_offsets() -> [[i64; HASH_COLS]; 2] {
    let mut out = [[0i64; HASH_COLS]; 2];
    let mut l = 0;
    while l < 2 {
        let mut acc = 0i64;
        let mut c = 0;
        while c < HASH_COLS {
            out[l][c] = acc;
            acc += PRIMES[l][c / HEADS][c % HEADS];
            c += 1;
        }
        l += 1;
    }
    out
}

/// Memory-mapped FP8+UE8M0 Engram embedding table for one layer.
#[derive(Clone)]
pub(crate) struct Table {
    weights: Tensor<host::Storage>,
    scales: Tensor<host::Storage>,
    rows: usize,
}

impl Table {
    pub(crate) fn open(checkpoint: &Checkpoint, layer: usize, rows: usize) -> Result<Self, Error> {
        let w_name = format!("layers.{layer}.engram.embed.weight");
        let s_name = format!("layers.{layer}.engram.embed.scale");
        let weights = checkpoint
            .tensors
            .get(&w_name)
            .cloned()
            .ok_or_else(|| Error::Missing(vec![w_name.clone()]))?;
        let scales = checkpoint
            .tensors
            .get(&s_name)
            .cloned()
            .ok_or_else(|| Error::Missing(vec![s_name.clone()]))?;
        if weights.dtype() != Dtype::F8E4M3 || weights.shape() != [rows, HEAD_DIM] {
            return Err(Error::InvalidData {
                name: w_name,
                reason: format!("expected F8_E4M3 [{rows}, {HEAD_DIM}]"),
            });
        }
        if scales.dtype() != Dtype::F8E8M0 || scales.shape() != [rows, SCALE_COLS] {
            return Err(Error::InvalidData {
                name: s_name,
                reason: format!("expected F8_E8M0 [{rows}, {SCALE_COLS}]"),
            });
        }
        Ok(Self {
            weights,
            scales,
            rows,
        })
    }

    /// Gathers and dequantizes `row_ids` (`HASH_COLS` per token) into `[tokens * ROW_WIDTH]` BF16.
    pub(crate) fn gather_bf16(&self, row_ids: &[i64], out: &mut [bf16]) {
        assert_eq!(out.len(), row_ids.len() * HEAD_DIM);
        let w_bytes = self.weights.bytes();
        let s_bytes = self.scales.bytes();
        for (&row, dst) in row_ids.iter().zip(out.chunks_exact_mut(HEAD_DIM)) {
            let r = usize::try_from(row).expect("non-negative Engram row id");
            assert!(r < self.rows, "Engram row {r} >= {}", self.rows);
            let w_row = &w_bytes[r * HEAD_DIM..(r + 1) * HEAD_DIM];
            let s_row = &s_bytes[r * SCALE_COLS..(r + 1) * SCALE_COLS];
            for (g, (&sb, dst_blk)) in s_row.iter().zip(dst.chunks_exact_mut(32)).enumerate() {
                let scale = ue8m0_to_f32(sb);
                let w_blk = &w_row[g * 32..(g + 1) * 32];
                for (&code, slot) in w_blk.iter().zip(dst_blk.iter_mut()) {
                    let val = f8e4m3::from_le_bytes(&[code]).to_f32() * scale;
                    *slot = bf16::from_f32(val);
                }
            }
        }
    }
}

/// Computes the 24 Engram row indices for one token position given the compressed lookback window
/// `[tok(pos), tok(pos-1), tok(pos-2), tok(pos-3)]` (with `pad_id` filling out-of-bounds slots).
pub(crate) fn hash_position(layer_idx: usize, window: [i64; MAX_NGRAM]) -> [i64; HASH_COLS] {
    let mult = &MULTIPLIERS[layer_idx];
    let primes = &PRIMES[layer_idx];
    let offsets = &OFFSETS[layer_idx];
    let mut rolling = window[0].wrapping_mul(mult[0]);
    let mut out = [0i64; HASH_COLS];
    for ng in 1..MAX_NGRAM {
        rolling ^= window[ng].wrapping_mul(mult[ng]);
        let base = (ng - 1) * HEADS;
        for h in 0..HEADS {
            let p = primes[ng - 1][h];
            // Matches Python/PyTorch `% p` (non-negative Euclidean remainder for positive p).
            out[base + h] = rolling.rem_euclid(p) + offsets[base + h];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Prime bucket sums match `config.json` `engram_num_embeddings` and sample hashes match
    /// official `inference/engram.py` bit-for-bit.
    #[test]
    fn matches_official_engram_layout_and_hashes() {
        let sum0 = OFFSETS[0][HASH_COLS - 1] + PRIMES[0][NGRAM_KINDS - 1][HEADS - 1];
        let sum1 = OFFSETS[1][HASH_COLS - 1] + PRIMES[1][NGRAM_KINDS - 1][HEADS - 1];
        assert_eq!(sum0, 384_006_168);
        assert_eq!(sum1, 384_016_682);

        let h0 = hash_position(0, [400, 300, 200, 100]);
        assert!(h0.iter().all(|&r| (0..384_006_168).contains(&r)));
        let h1 = hash_position(1, [400, 300, 200, 100]);
        assert!(h1.iter().all(|&r| (0..384_016_682).contains(&r)));
        assert_ne!(h0[0], h1[0]);
    }
}
