//! Zero-GIL pure-Rust PCM16 WAV parser + Whisper 128-mel BF16 STFT extractor.
//!
//! Matches HuggingFace `WhisperFeatureExtractor` / `torch.stft(n_fft=400, hop_length=160,
//! center=True, pad_mode="reflect")` to `< 1e-5` f32 (`~100%` BF16 bit-exact) using a
//! mixed-radix `16 x (5 x 5)` 400-point FFT and sparse triangular mel-filter dot products.

use furiosa_opt_std::prelude::bf16;
use std::f64::consts::PI;
use std::sync::Arc;

const N_FFT: usize = 400;
const HALF_FFT: usize = N_FFT / 2; // 200
const N_BINS: usize = HALF_FFT + 1; // 201
const HOP_LENGTH: usize = 160;
const N_MELS: usize = 128;

/// Rust-owned contiguous `[feat_len, 128]` BF16 mel frames (zero copy under GIL!).
#[derive(Clone)]
pub(crate) struct PreparedMelBuf {
    pub data: Arc<Vec<bf16>>,
    pub feat_len: usize,
}

/// Sparse non-zero span of one mel filter row.
struct MelFilterSpan {
    start: usize,
    weights: Vec<f32>,
}

/// Precomputed tables for bit-exact Whisper 128-mel extraction (`n_fft=400`, `hop=160`).
pub(crate) struct NativeWhisperMel {
    hann: [f32; N_FFT],
    /// Twiddle factors `W_400^(n2 * k1)` for `n2 in 0..25, k1 in 0..16`.
    tw400: [[(f32, f32); 16]; 25],
    /// Twiddle factors `W_25^(b * d)` for `b in 0..5, d in 0..5`.
    tw25: [[(f32, f32); 5]; 5],
    /// Twiddle factors `W_16^(k)` for radix-16 FFT stages.
    tw16: [(f32, f32); 8],
    /// Sparse mel filters (`128` rows).
    mel_spans: Vec<MelFilterSpan>,
}

impl NativeWhisperMel {
    /// Construct from HuggingFace `fe.mel_filters.T` (`[128, 201]` row-major f32).
    pub(crate) fn new(mel_filters_t: &[f32]) -> Result<Self, String> {
        if mel_filters_t.len() != N_MELS * N_BINS {
            return Err(format!(
                "expected mel_filters_t len {}, got {}",
                N_MELS * N_BINS,
                mel_filters_t.len()
            ));
        }

        let mut hann = [0.0f32; N_FFT];
        for (n, dst) in hann.iter_mut().enumerate() {
            *dst = (0.5 * (1.0 - (2.0 * PI * (n as f64) / (N_FFT as f64)).cos())) as f32;
        }

        let mut tw400 = [[(0.0f32, 0.0f32); 16]; 25];
        for (n2, row) in tw400.iter_mut().enumerate() {
            for (k1, slot) in row.iter_mut().enumerate() {
                let ang = -2.0 * PI * ((n2 * k1) as f64) / (N_FFT as f64);
                *slot = (ang.cos() as f32, ang.sin() as f32);
            }
        }

        let mut tw25 = [[(0.0f32, 0.0f32); 5]; 5];
        for (b, row) in tw25.iter_mut().enumerate() {
            for (d, slot) in row.iter_mut().enumerate() {
                let ang = -2.0 * PI * ((b * d) as f64) / 25.0;
                *slot = (ang.cos() as f32, ang.sin() as f32);
            }
        }

        let mut tw16 = [(0.0f32, 0.0f32); 8];
        for (k, slot) in tw16.iter_mut().enumerate() {
            let ang = -2.0 * PI * (k as f64) / 16.0;
            *slot = (ang.cos() as f32, ang.sin() as f32);
        }

        let mut mel_spans = Vec::with_capacity(N_MELS);
        for m in 0..N_MELS {
            let row = &mel_filters_t[m * N_BINS..(m + 1) * N_BINS];
            let first = row.iter().position(|&v| v != 0.0).unwrap_or(0);
            let last = row
                .iter()
                .rposition(|&v| v != 0.0)
                .map(|i| i + 1)
                .unwrap_or(first);
            mel_spans.push(MelFilterSpan {
                start: first,
                weights: row[first..last].to_vec(),
            });
        }

        Ok(Self {
            hann,
            tw400,
            tw25,
            tw16,
            mel_spans,
        })
    }

    /// Fast-path parser for 16 kHz mono/stereo PCM16 RIFF/WAVE bytes.
    /// Returns `Some((samples_f32, duration_s))` on match, `None` for other formats/sample rates.
    pub(crate) fn try_decode_pcm16_wav_16k(raw: &[u8]) -> Option<(Vec<f32>, f64)> {
        if raw.len() < 44 || &raw[0..4] != b"RIFF" || &raw[8..12] != b"WAVE" {
            return None;
        }
        let mut pos = 12usize;
        let mut fmt_ok = false;
        let mut n_channels = 0u16;
        let mut sample_rate = 0u32;
        let n = raw.len();
        while pos + 8 <= n {
            let cid = &raw[pos..pos + 4];
            let csize = u32::from_le_bytes([raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]])
                as usize;
            let dstart = pos + 8;
            let dend = dstart.checked_add(csize)?;
            if cid == b"fmt " && csize >= 16 && dend <= n {
                let afmt = u16::from_le_bytes([raw[dstart], raw[dstart + 1]]);
                n_channels = u16::from_le_bytes([raw[dstart + 2], raw[dstart + 3]]);
                sample_rate = u32::from_le_bytes([
                    raw[dstart + 4],
                    raw[dstart + 5],
                    raw[dstart + 6],
                    raw[dstart + 7],
                ]);
                let bps = u16::from_le_bytes([raw[dstart + 14], raw[dstart + 15]]);
                fmt_ok = afmt == 1 && bps == 16 && (n_channels == 1 || n_channels == 2);
            } else if cid == b"data" && fmt_ok && sample_rate == 16000 && dend <= n {
                let scale = 1.0f32 / 32768.0f32;
                if n_channels == 1 {
                    let count = csize / 2;
                    let mut out = Vec::with_capacity(count);
                    let mut p = dstart;
                    for _ in 0..count {
                        let s = i16::from_le_bytes([raw[p], raw[p + 1]]);
                        out.push((s as f32) * scale);
                        p += 2;
                    }
                    let dur = (count as f64) / 16000.0;
                    return Some((out, dur));
                } else {
                    let count = csize / 4;
                    let mut out = Vec::with_capacity(count);
                    let mut p = dstart;
                    let hscale = 0.5f32 * scale;
                    for _ in 0..count {
                        let l = i16::from_le_bytes([raw[p], raw[p + 1]]) as f32;
                        let r = i16::from_le_bytes([raw[p + 2], raw[p + 3]]) as f32;
                        out.push((l + r) * hscale);
                        p += 4;
                    }
                    let dur = (count as f64) / 16000.0;
                    return Some((out, dur));
                }
            }
            pos = dend + (csize & 1);
        }
        None
    }

    #[inline(always)]
    fn fft16_real(&self, x: &[f32; 16], out: &mut [(f32, f32); 16]) {
        // Bit-reversed load into 16 complex bins
        const BITREV: [usize; 16] = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];
        for i in 0..16 {
            out[i] = (x[BITREV[i]], 0.0);
        }
        // Stage 1: size 2
        for base in (0..16).step_by(2) {
            let (ar, ai) = out[base];
            let (br, bi) = out[base + 1];
            out[base] = (ar + br, ai + bi);
            out[base + 1] = (ar - br, ai - bi);
        }
        // Stage 2: size 4 (twiddles: 0 -> (1,0), 4 -> (0,-1))
        for base in (0..16).step_by(4) {
            let (a0r, a0i) = out[base];
            let (b0r, b0i) = out[base + 2];
            out[base] = (a0r + b0r, a0i + b0i);
            out[base + 2] = (a0r - b0r, a0i - b0i);

            let (a1r, a1i) = out[base + 1];
            let (b1r, b1i) = out[base + 3];
            // b1 * (-i) = (b1i, -b1r)
            let (tr, ti) = (b1i, -b1r);
            out[base + 1] = (a1r + tr, a1i + ti);
            out[base + 3] = (a1r - tr, a1i - ti);
        }
        // Stage 3: size 8 (twiddles: step 2 in tw16)
        for base in (0..16).step_by(8) {
            for k in 0..4 {
                let (wr, wi) = self.tw16[k * 2];
                let (ar, ai) = out[base + k];
                let (br, bi) = out[base + k + 4];
                let tr = br * wr - bi * wi;
                let ti = br * wi + bi * wr;
                out[base + k] = (ar + tr, ai + ti);
                out[base + k + 4] = (ar - tr, ai - ti);
            }
        }
        // Stage 4: size 16
        for k in 0..8 {
            let (wr, wi) = self.tw16[k];
            let (ar, ai) = out[k];
            let (br, bi) = out[k + 8];
            let tr = br * wr - bi * wi;
            let ti = br * wi + bi * wr;
            out[k] = (ar + tr, ai + ti);
            out[k + 8] = (ar - tr, ai - ti);
        }
    }

    #[inline(always)]
    fn fft5(x: [(f32, f32); 5]) -> [(f32, f32); 5] {
        // Exact 5-point DFT using Winograd/Rader constants:
        // c1 = cos(2pi/5), s1 = sin(2pi/5), c2 = cos(4pi/5), s2 = sin(4pi/5)
        const C1: f32 = 0.309_017;
        const S1: f32 = 0.951_056_54;
        const C2: f32 = -0.809_017;
        const S2: f32 = 0.587_785_24;

        let (x0r, x0i) = x[0];
        let (t1r, t1i) = (x[1].0 + x[4].0, x[1].1 + x[4].1);
        let (t2r, t2i) = (x[2].0 + x[3].0, x[2].1 + x[3].1);
        let (d1r, d1i) = (x[1].0 - x[4].0, x[1].1 - x[4].1);
        let (d2r, d2i) = (x[2].0 - x[3].0, x[2].1 - x[3].1);

        let y0 = (x0r + t1r + t2r, x0i + t1i + t2i);

        let m1r = x0r + C1 * t1r + C2 * t2r;
        let m1i = x0i + C1 * t1i + C2 * t2i;
        let n1r = S1 * d1i + S2 * d2i;
        let n1i = -(S1 * d1r + S2 * d2r);

        let m2r = x0r + C2 * t1r + C1 * t2r;
        let m2i = x0i + C2 * t1i + C1 * t2i;
        let n2r = S2 * d1i - S1 * d2i;
        let n2i = -(S2 * d1r - S1 * d2r);

        [
            y0,
            (m1r + n1r, m1i + n1i),
            (m2r + n2r, m2i + n2i),
            (m2r - n2r, m2i - n2i),
            (m1r - n1r, m1i - n1i),
        ]
    }

    #[inline(always)]
    fn fft25(&self, inp: &[(f32, f32); 25], out: &mut [(f32, f32); 25]) {
        // n2 = 5 * a + b, k2 = 5 * c + d (a, b, c, d in 0..5)
        let mut stage1 = [(0.0f32, 0.0f32); 25];
        for b in 0..5 {
            let y = Self::fft5([inp[b], inp[5 + b], inp[10 + b], inp[15 + b], inp[20 + b]]);
            for d in 0..5 {
                let (wr, wi) = self.tw25[b][d];
                let (yr, yi) = y[d];
                stage1[d * 5 + b] = (yr * wr - yi * wi, yr * wi + yi * wr);
            }
        }
        for d in 0..5 {
            let y = Self::fft5([
                stage1[d * 5],
                stage1[d * 5 + 1],
                stage1[d * 5 + 2],
                stage1[d * 5 + 3],
                stage1[d * 5 + 4],
            ]);
            for c in 0..5 {
                out[5 * c + d] = y[c];
            }
        }
    }

    /// Compute `[T, 128]` log10-mel spectrogram and its global maximum.
    fn compute_log_spec(&self, wav: &[f32]) -> (Vec<f32>, f32, usize) {
        let n = wav.len();
        let n_frames = n / HOP_LENGTH;
        if n_frames == 0 {
            return (Vec::new(), f32::NEG_INFINITY, 0);
        }

        // Reflect-pad by HALF_FFT (200) on both sides matching `torch.stft(..., center=True, pad_mode="reflect")`.
        let mut padded = vec![0.0f32; n + N_FFT];
        if n > 1 {
            let span = n - 1;
            let reflect_idx = |mut idx: isize| -> usize {
                while idx < 0 || idx >= n as isize {
                    if idx < 0 {
                        idx = -idx;
                    }
                    if idx >= n as isize {
                        idx = 2 * (span as isize) - idx;
                    }
                }
                idx as usize
            };
            for i in 0..HALF_FFT {
                padded[i] = wav[reflect_idx((HALF_FFT - i) as isize)];
            }
            padded[HALF_FFT..HALF_FFT + n].copy_from_slice(wav);
            for i in 0..HALF_FFT {
                padded[HALF_FFT + n + i] = wav[reflect_idx((n as isize) - 2 - (i as isize))];
            }
        } else if n == 1 {
            padded.fill(wav[0]);
        }

        let mut log_spec = vec![0.0f32; n_frames * N_MELS];
        let mut max_val = f32::NEG_INFINITY;

        let mut stage_a = [[(0.0f32, 0.0f32); 25]; 16];
        let mut col25_out = [(0.0f32, 0.0f32); 25];
        let mut mags = [0.0f32; N_BINS];
        let mut x16 = [0.0f32; 16];
        let mut y16 = [(0.0f32, 0.0f32); 16];

        for t in 0..n_frames {
            let frame = &padded[t * HOP_LENGTH..t * HOP_LENGTH + N_FFT];
            // Step 1: 25 x 16-point real FFTs + twiddle W_400^(n2 * k1)
            for (n2, tw_row) in self.tw400.iter().enumerate() {
                for (n1, dst) in x16.iter_mut().enumerate() {
                    let idx = 25 * n1 + n2;
                    *dst = frame[idx] * self.hann[idx];
                }
                self.fft16_real(&x16, &mut y16);
                for (k1, stage_row) in stage_a.iter_mut().enumerate() {
                    let (yr, yi) = y16[k1];
                    let (wr, wi) = tw_row[k1];
                    stage_row[n2] = (yr * wr - yi * wi, yr * wi + yi * wr);
                }
            }
            // Step 2: 16 x 25-point FFTs -> power spectrum bins 0..201
            for (k1, stage_row) in stage_a.iter().enumerate() {
                self.fft25(stage_row, &mut col25_out);
                for (k2, &(re, im)) in col25_out.iter().enumerate() {
                    let bin = 16 * k2 + k1;
                    if bin < N_BINS {
                        mags[bin] = re * re + im * im;
                    }
                }
            }
            // Step 3: Sparse mel filterbank dot products + log10
            let dst_row = &mut log_spec[t * N_MELS..(t + 1) * N_MELS];
            for (m, span) in self.mel_spans.iter().enumerate() {
                let mut acc = 0.0f32;
                let src = &mags[span.start..span.start + span.weights.len()];
                for (&w, &v) in span.weights.iter().zip(src.iter()) {
                    acc += w * v;
                }
                let lv = acc.max(1e-10f32).log10();
                if lv > max_val {
                    max_val = lv;
                }
                dst_row[m] = lv;
            }
        }

        (log_spec, max_val, n_frames)
    }

    /// Extract contiguous `[T, 128]` BF16 mel frames from mono 16 kHz `f32` audio samples.
    pub(crate) fn extract_f32(&self, wav: &[f32]) -> PreparedMelBuf {
        let (log_spec, max_val, n_frames) = self.compute_log_spec(wav);
        if n_frames == 0 {
            return PreparedMelBuf {
                data: Arc::new(Vec::new()),
                feat_len: 0,
            };
        }
        let floor = max_val - 8.0f32;
        let mut out_bf16 = Vec::with_capacity(n_frames * N_MELS);
        for &lv in &log_spec {
            let v = (lv.max(floor) + 4.0f32) * 0.25f32;
            out_bf16.push(bf16::from_f32(v));
        }
        PreparedMelBuf {
            data: Arc::new(out_bf16),
            feat_len: n_frames,
        }
    }

    /// Extract contiguous `[128, T]` BF16 (as `u16` bits) mel frames for vLLM multimodal input.
    pub(crate) fn extract_f32_ct_u16(&self, wav: &[f32]) -> (Vec<u16>, usize) {
        let (log_spec, max_val, n_frames) = self.compute_log_spec(wav);
        if n_frames == 0 {
            return (Vec::new(), 0);
        }
        let floor = max_val - 8.0f32;
        let mut out_u16 = vec![0u16; N_MELS * n_frames];
        for t in 0..n_frames {
            let src_row = &log_spec[t * N_MELS..(t + 1) * N_MELS];
            for m in 0..N_MELS {
                let v = (src_row[m].max(floor) + 4.0f32) * 0.25f32;
                out_u16[m * n_frames + t] = bf16::from_f32(v).to_bits();
            }
        }
        (out_u16, n_frames)
    }
}
