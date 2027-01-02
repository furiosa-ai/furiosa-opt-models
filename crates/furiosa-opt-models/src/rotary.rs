//! The rotary tables a host computes: the frequency of each rotated pair, and the rotation of a row
//! by its position.

use furiosa_opt_std::prelude::{AxisName, bf16};
use std::io;
use std::marker::PhantomData;

/// The `R / 2` rotated pairs' frequencies in radians per position and every rotation's amplitude,
/// positive and finite in FP32; coordinates `i` and `i + R / 2` turn at pair `i`'s.
#[derive(Debug)]
pub(crate) struct PairFrequencies<R> {
    pairs: Vec<f32>,
    amplitude: f32,
    rotated: PhantomData<fn() -> R>,
}

impl<R: AxisName> PairFrequencies<R> {
    /// The frequencies of `pairs` at `amplitude`, rounded to FP32; another count than `R / 2`, or
    /// a frequency or amplitude FP32 does not hold as a positive finite value, is refused.
    pub(crate) fn new(pairs: &[f64], amplitude: f64) -> io::Result<Self> {
        let held = |value: f32| value.is_normal() && value > 0.0;
        let rounded: Vec<f32> = pairs.iter().map(|&frequency| frequency as f32).collect();
        match pairs.len() * 2 == R::SIZE && rounded.iter().all(|&f| held(f)) {
            true if held(amplitude as f32) => Ok(Self {
                pairs: rounded,
                amplitude: amplitude as f32,
                rotated: PhantomData,
            }),
            _ => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "rotary frequencies: found {pairs:?} at amplitude {amplitude}, compiled {} \
                     positive finite pairs at a positive finite amplitude",
                    R::SIZE / 2
                ),
            )),
        }
    }

    /// The unscaled spectrum of base `theta` over a `Head`-wide head: pair `i` turns at
    /// `theta^(-2i / Head)`, at amplitude one.
    pub(crate) fn unscaled<Head: AxisName>(theta: f32) -> io::Result<Self> {
        let theta = f64::from(theta);
        let pairs: Vec<f64> = (0..R::SIZE / 2)
            .map(|pair| theta.powf(-2.0 * pair as f64 / Head::SIZE as f64))
            .collect();
        Self::new(&pairs, 1.0)
    }

    /// The unscaled spectrum of base `theta` over a whole head, each power rounded to FP32 before
    /// its reciprocal.
    pub(crate) fn rounded(theta: f32) -> Self {
        let power = |pair: usize| theta.powf(2.0 * pair as f32 / R::SIZE as f32);
        Self {
            pairs: (0..R::SIZE / 2).map(|pair| 1.0 / power(pair)).collect(),
            amplitude: 1.0,
            rotated: PhantomData,
        }
    }

    /// The frequency of each pair.
    pub(crate) fn pairs(&self) -> &[f32] {
        &self.pairs
    }

    /// The amplitude every pair's rotation scales by.
    pub(crate) fn amplitude(&self) -> f32 {
        self.amplitude
    }
}

/// The rotation of a row at `position` by the frequency of each pair, the low half and the high
/// half as the kernels' `Rotation` holds a row.
pub(crate) fn turns(pairs: &[f32], position: usize) -> [Vec<bf16>; 2] {
    let row = |low: fn(f32) -> f32, high: fn(f32) -> f32| {
        let half = |table: fn(f32) -> f32| {
            (pairs.iter()).map(move |pair| bf16::from_f32(table(position as f32 * pair)))
        };
        half(low).chain(half(high)).collect()
    };
    [row(f32::cos, f32::sin), row(|angle| -angle.sin(), f32::cos)]
}

#[cfg(test)]
mod tests {
    use super::*;
    use furiosa_opt_std::prelude::*;

    axes![Head = 128];

    /// A spectrum binds the FP32 frequency of each of its pairs, the first pair's too, from the
    /// largest to the smallest one FP32 holds, and its amplitude; another pair count, or a
    /// frequency or amplitude FP32 rounds to zero or infinity, is refused.
    #[test]
    fn binds_every_pair_frequency() {
        let pairs = |first: f64, last: f64| {
            let mut pairs = vec![1.0; Head::SIZE / 2];
            (pairs[0], pairs[Head::SIZE / 2 - 1]) = (first, last);
            pairs
        };
        let held = PairFrequencies::<Head>::new(&pairs(0.5, 1e-30), 1.25).unwrap();
        assert_eq!(
            (held.pairs()[0], held.pairs()[Head::SIZE / 2 - 1]),
            (0.5, 1e-30)
        );
        assert_eq!(held.amplitude(), 1.25);
        for (refused, amplitude) in [
            (pairs(1.0, 1e-50), 1.0),
            (pairs(1e40, 1.0), 1.0),
            (pairs(0.0, 1.0), 1.0),
            (vec![1.0; 3], 1.0),
            (pairs(1.0, 1.0), 0.0),
            (pairs(1.0, 1.0), 1e40),
        ] {
            let refusal = PairFrequencies::<Head>::new(&refused, amplitude).unwrap_err();
            assert_eq!(refusal.kind(), io::ErrorKind::Unsupported, "{refusal}");
        }
    }

    /// Rows turn by the same BF16 bits whatever computes them: FNV-1a over the rows of a spread of
    /// positions, for each base a table is rounded for.
    #[test]
    fn turns_rows_by_frozen_bits() {
        let digest = |theta: f32| {
            let pairs = PairFrequencies::<Head>::rounded(theta);
            let rows = (0..4096).chain((4096..131_072).step_by(997));
            let values = rows.flat_map(|position| turns(pairs.pairs(), position).concat());
            values.fold(0xcbf2_9ce4_8422_2325_u64, |hash, value| {
                (hash ^ u64::from(value.to_bits())).wrapping_mul(0x0100_0000_01b3)
            })
        };
        let digests = [1e6, 5e6].map(digest);
        let frozen = [0xffe2_e8bf_2b83_d1a5, 0xbb28_d44d_c19b_3515];
        assert_eq!(digests, frozen, "{digests:#x?}");
    }

    /// Each half of a row turns by the cosines and sines of FP64 angles within what FP32
    /// frequencies and BF16 values round.
    #[test]
    fn turns_each_pair_by_its_angle() {
        let pairs = PairFrequencies::<Head>::unscaled::<Head>(1e4).unwrap();
        for position in [0, 1, 777, 131_071] {
            let [low, high] = turns(pairs.pairs(), position);
            for pair in 0..Head::SIZE / 2 {
                let inverse = 1e4_f64.powf(-2.0 * pair as f64 / Head::SIZE as f64);
                let (sin, cos) = (position as f64 * inverse).sin_cos();
                let half = Head::SIZE / 2;
                let row = [low[pair], low[half + pair], high[pair], high[half + pair]];
                for (value, expected) in row.into_iter().zip([cos, sin, -sin, cos]) {
                    let far = (f64::from(value.to_f32()) - expected).abs();
                    assert!(far < 0.02, "position {position} pair {pair}: {far}");
                }
            }
        }
    }
}
