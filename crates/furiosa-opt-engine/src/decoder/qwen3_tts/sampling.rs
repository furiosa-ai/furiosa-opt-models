//! Host-side Top-K / Top-P / temperature sampling and SplitMix64 seed helpers for Qwen3-TTS.

use super::invalid;
use std::io;

pub(super) fn mix_seed_i32(seed: u64) -> i32 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let lo = (z ^ (z >> 32)) as u32;
    (if lo == 0 { 0x6D2B_79F5 } else { lo }) as i32
}

/// How a host picks an entry from its FP32 scores: the first highest at temperature 0, else a
/// draw from the softmax of the scores over `temperature`, of the `top_k` highest (all at 0) and
/// of those the fewest whose mass reaches `top_p`, as Transformers samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
}

impl Sampling {
    /// A sampled pick with Transformers' valid parameter ranges.
    pub fn new(temperature: f32, top_k: usize, top_p: f32) -> io::Result<Self> {
        let sampling = Self {
            temperature,
            top_k,
            top_p,
        };
        sampling.validate()?;
        Ok(sampling)
    }

    pub fn validate(&self) -> io::Result<()> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(invalid(
                "sampling temperature must be finite and nonnegative",
            ));
        }
        if !self.top_p.is_finite() || !(0.0 < self.top_p && self.top_p <= 1.0) {
            return Err(invalid("sampling top_p must be finite and in (0, 1]"));
        }
        Ok(())
    }

    /// The first highest score's.
    pub const GREEDY: Self = Self {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
    };

    /// The entry of `scores` this sampling picks with the uniform draw `uniform` in [0, 1).
    pub fn pick(&self, scores: &[f32], uniform: f64) -> io::Result<usize> {
        if scores.is_empty() {
            return Err(invalid("sampling requires at least one score"));
        }
        if !uniform.is_finite() || !(0.0..1.0).contains(&uniform) {
            return Err(invalid("sampling draw must be finite and in [0, 1)"));
        }
        let mut order = Vec::with_capacity(scores.len());
        let mut weights = Vec::with_capacity(scores.len());
        Ok(self.pick_with_scratch(scores, uniform, &mut order, &mut weights))
    }

    /// Same as [`Self::pick`], reusing caller-provided scratch buffers.
    pub fn pick_with_scratch(
        &self,
        scores: &[f32],
        uniform: f64,
        order: &mut Vec<(f32, usize)>,
        weights: &mut Vec<f64>,
    ) -> usize {
        let first = (0..scores.len()).fold(
            0,
            |best, at| if scores[at] > scores[best] { at } else { best },
        );
        if self.temperature <= 0.0 || scores.len() < 2 {
            return first;
        }
        let temperature = f64::from(self.temperature);
        let descending =
            |a: &(f32, usize), b: &(f32, usize)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
        order.clear();
        order.extend(scores.iter().copied().enumerate().map(|(i, s)| (s, i)));
        if self.top_k > 0 && self.top_k < order.len() {
            order.select_nth_unstable_by(self.top_k - 1, descending);
            order.truncate(self.top_k);
        }
        order.sort_by(descending);
        let highest = f64::from(order[0].0) / temperature;
        weights.clear();
        weights.extend(
            order
                .iter()
                .map(|&(s, _)| (f64::from(s) / temperature - highest).exp()),
        );
        if self.top_p < 1.0 {
            let total: f64 = weights.iter().sum();
            let (mut mass, mut kept) = (0.0, 0);
            while kept < weights.len() && (kept == 0 || mass < f64::from(self.top_p)) {
                mass += weights[kept] / total;
                kept += 1;
            }
            weights.truncate(kept);
        }
        let total: f64 = weights.iter().sum();
        if !(total.is_finite() && total > 0.0) {
            return first;
        }
        let mut target = uniform * total;
        for (at, weight) in weights.iter().enumerate() {
            if target < *weight {
                return order[at].1;
            }
            target -= weight;
        }
        order[weights.len() - 1].1
    }
}

/// A row's uniform draws, SplitMix64 from its seed.
pub(super) struct Draws(pub(super) u64);

impl Draws {
    /// The next draw in [0, 1).
    pub(super) fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut mixed = self.0;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^= mixed >> 31;
        (mixed >> 11) as f64 / (1u64 << 53) as f64
    }
}
